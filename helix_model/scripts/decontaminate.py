#!/usr/bin/env python3
"""Remove pretraining windows that overlap evaluation sequences, with provenance.

A pretraining record is removed when it contains at least ``--min-containment`` of
the distinct canonical k-mers (both strands; RNA U equals DNA T) of any selected
evaluation sequence. By default the validation, test, and unspecified partitions of
every ``--eval`` JSONL are checked. The script fails closed: every evaluation file
must exist with its manifest, and at least one evaluation sequence must be indexable.

Corpus windows do not overlap, so an evaluation sequence cut by a window boundary
can fall below the threshold in both halves. Consecutive corpus lines from the same
source record whose coordinates touch or overlap are therefore also scored as one
span (the union of both windows, including the k-mers across the cut). When an
evaluation sequence reaches the threshold only in that union, both windows are
removed (reason ``straddle``). The corpus is streamed with a one-line lookahead.

Writes the kept records (byte-identical JSONL lines), a manifest for them, and a
JSONL of removed record ids with the matching evaluation record and the reason.

Usage (from the repository root)::

    python helix_model/scripts/decontaminate.py \\
        --corpus helix_model/data/processed/joint_dna_rna_pretrain_v1.jsonl \\
        --eval helix_model/data/processed/gue__prom_core_all.jsonl \\
        --out helix_model/data/processed/joint_dna_rna_pretrain_v1_decontam.jsonl \\
        --manifest-out helix_model/data/manifests/joint_dna_rna_pretrain_v1_decontam.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from helix.data.kmers import _CODES, _INVALID, kmer_codes
from helix.data.manifest import Manifest, data_provenance_hashes, find_manifest, sha256_file
from helix.data.schema import SequenceRecord

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "validation": "validation",
    "valid": "validation",
    "val": "validation",
    "dev": "validation",
    "test": "test",
}


_BATCH_CHARS = 1 << 15  # characters per vectorized batch; small enough to stay in cache
_HASH_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)  # Fibonacci hashing for the prefilter
_MAX_FILTER_BITS = 31  # prefilter of at most 256 MB


def _bit_stream(bases: np.ndarray, reverse_complement: bool) -> np.ndarray:
    """Pack 2-bit base codes, first base in the high bits, into ``uint64`` words.

    With ``reverse_complement`` the packed string is the reverse complement of
    ``bases``. Two spare words follow the data so word reads past the end are safe.
    """
    if reverse_complement:
        bases = np.subtract(np.uint8(3), bases[::-1])
    padded = np.zeros(((bases.size + 31) // 32 + 2) * 32, dtype=np.uint8)
    padded[: bases.size] = bases
    quads = padded.reshape(-1, 4)
    packed = (quads[:, 0] << 6) | (quads[:, 1] << 4) | (quads[:, 2] << 2) | quads[:, 3]
    return packed.view(">u8").astype(np.uint64)


_LEFT = np.arange(32, dtype=np.uint64) * np.uint64(2)  # bit offset of base r in a word
_RIGHT = np.uint64(64) - _LEFT


def _extract(words: np.ndarray, n: int) -> np.ndarray:
    """The 64 bits (32 bases) that start at each of the first ``n`` base positions.

    Position ``32 * q + r`` takes word ``q`` shifted left by ``2 * r`` bits and the top
    bits of word ``q + 1``, laid out as a ``(words, 32)`` broadcast.
    """
    n_words = (n + 31) // 32
    out = np.left_shift(words[:n_words, None], _LEFT)
    out |= np.right_shift(words[1 : n_words + 1, None], _RIGHT)  # a shift by 64 gives 0 in NumPy
    return out.reshape(-1)[:n]


def _canonical_codes(bases: np.ndarray, k: int) -> np.ndarray:
    """``min(forward, reverse complement)`` packed code of every k-mer position.

    Equal to :func:`helix.data.kmers.kmer_codes` with ``canonical=True`` at every
    position where the k-mer holds no invalid base. ``bases`` holds codes 0-3 (invalid
    positions as 0; the caller masks those k-mers).
    """
    n = bases.size - k + 1
    drop = np.uint64(64 - 2 * k)
    forward = _extract(_bit_stream(bases, False), n)
    forward >>= drop
    reverse = _extract(_bit_stream(bases, True), n)
    reverse >>= drop
    return np.minimum(forward, reverse[::-1])


def _split(record: SequenceRecord) -> str:
    raw = str(record.meta.get("source_split") or "").strip().lower()
    return _SPLIT_ALIASES.get(raw, "unspecified")


def _iter_jsonl(path: Path) -> Iterator[SequenceRecord]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield SequenceRecord.from_json(line)


class EvaluationIndex:
    """Sorted canonical k-mers of the evaluation sequences and their owners.

    Steady memory is about 20 bytes per evaluation k-mer (sorted uint64 k-mers, int32
    owners, and the distinct k-mers); ``freeze`` peaks near 24 bytes per k-mer.
    """

    def __init__(self, k: int):
        self.k = k
        self.labels: list[tuple[str, str]] = []  # (evaluation set, record id)
        self._kmers: list[np.ndarray] = []
        self.sizes = np.empty(0, dtype=np.int64)
        self.sorted_kmers = np.empty(0, dtype=np.uint64)
        self.sorted_owners = np.empty(0, dtype=np.int32)
        self.unique_kmers = np.empty(0, dtype=np.uint64)
        self._filter = np.zeros(1, dtype=np.uint64)  # one-hash bit prefilter of unique_kmers
        self._filter_shift = np.uint64(64)
        self.n_kmers = 0
        self.too_short = 0

    def add(self, eval_set: str, record: SequenceRecord, index: int) -> None:
        kmers = np.unique(kmer_codes(record.sequence, self.k, canonical=True))
        if kmers.size == 0:
            self.too_short += 1
            return
        self.labels.append((eval_set, record.record_id or f"idx{index}"))
        self._kmers.append(kmers)

    def freeze(self) -> None:
        if not self._kmers:
            raise ValueError(
                f"No evaluation sequence is at least k={self.k} valid bases long; "
                "nothing can be checked"
            )
        self.sizes = np.array([part.size for part in self._kmers], dtype=np.int64)
        kmers = np.concatenate(self._kmers)
        self._kmers = []
        order = np.argsort(kmers, kind="stable")
        self.sorted_kmers = kmers[order]
        del kmers
        owners = np.repeat(np.arange(self.sizes.size, dtype=np.int32), self.sizes)
        self.sorted_owners = owners[order]
        del owners, order
        distinct = np.ones(self.sorted_kmers.size, dtype=bool)
        distinct[1:] = self.sorted_kmers[1:] != self.sorted_kmers[:-1]
        self.unique_kmers = self.sorted_kmers[distinct]
        self.n_kmers = int(self.sorted_kmers.size)
        # About 16 filter bits per distinct k-mer (capped), so a random window k-mer
        # reaches the exact binary search only a few percent of the time.
        bits = min(_MAX_FILTER_BITS, max(16, int(self.unique_kmers.size * 16).bit_length()))
        self._filter = np.zeros(1 << (bits - 6), dtype=np.uint64)
        self._filter_shift = np.uint64(64 - bits)
        for start in range(0, self.unique_kmers.size, 1 << 22):
            slot = (self.unique_kmers[start : start + (1 << 22)] * _HASH_MULTIPLIER) >> self._filter_shift
            bit = np.left_shift(np.uint64(1), slot & np.uint64(63))
            np.bitwise_or.at(self._filter, slot >> np.uint64(6), bit)

    def batch_hits(self, sequences: list[str]) -> list[np.ndarray]:
        """:meth:`hits` for many sequences at once.

        The sequences are joined with ``N`` (which no k-mer may contain) and encoded
        together, so the cost per window is a few vector operations on both strands
        and one bit lookup per k-mer. Only the few k-mers that pass the prefilter
        reach the binary search. Results equal ``[self.hits(s) for s in sequences]``.
        """
        k = self.k
        empty = np.empty(0, dtype=np.uint64)
        out = [empty] * len(sequences)
        lengths = np.fromiter((len(sequence) for sequence in sequences), dtype=np.int64)
        if lengths.size == 0 or int(lengths.max()) < k:
            return out
        text = "N".join(sequences).encode("ascii", errors="replace")
        codes = _CODES.take(np.frombuffer(text, dtype=np.uint8))
        invalid = np.flatnonzero(codes == _INVALID)  # N separators and other symbols
        codes[invalid] = 0
        canonical = _canonical_codes(codes, k)
        slot = (canonical * _HASH_MULTIPLIER) >> self._filter_shift
        probe = self._filter[slot >> np.uint64(6)] >> (slot & np.uint64(63))
        probe &= np.uint64(1)
        position = np.flatnonzero(probe)
        # Drop k-mers that contain an invalid base (including the window separators).
        next_invalid = np.append(invalid, codes.size + k)[np.searchsorted(invalid, position)]
        position = position[next_invalid >= position + k]
        if position.size == 0:
            return out
        found = canonical[position]
        at = np.minimum(np.searchsorted(self.unique_kmers, found), self.unique_kmers.size - 1)
        member = self.unique_kmers[at] == found
        position, found = position[member], found[member]
        if position.size == 0:
            return out
        starts = np.concatenate(([0], np.cumsum(lengths + 1)))[:-1]
        owner = np.searchsorted(starts, position, side="right") - 1
        cuts = np.flatnonzero(np.diff(owner)) + 1
        for chunk_owner, chunk in zip(
            owner[np.concatenate(([0], cuts))], np.split(found, cuts), strict=True
        ):
            out[int(chunk_owner)] = np.unique(chunk)
        return out

    def hits(self, sequence: str) -> np.ndarray:
        """Sorted distinct canonical k-mers of ``sequence`` that occur in the index."""
        kmers = np.unique(kmer_codes(sequence, self.k, canonical=True))
        if kmers.size == 0:
            return kmers
        position = np.searchsorted(self.unique_kmers, kmers)
        position = np.minimum(position, self.unique_kmers.size - 1)
        return kmers[self.unique_kmers[position] == kmers]

    def containment(self, hits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Owners sharing a k-mer with ``hits`` (distinct) and their containment."""
        if hits.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        left = np.searchsorted(self.sorted_kmers, hits, side="left")
        right = np.searchsorted(self.sorted_kmers, hits, side="right")
        lengths = right - left
        starts = np.repeat(left - np.cumsum(lengths) + lengths, lengths)
        owners = self.sorted_owners[np.arange(int(lengths.sum())) + starts]
        found, counts = np.unique(owners, return_counts=True)
        return found, counts / self.sizes[found]

    def best_match(self, sequence: str) -> tuple[int, float]:
        """Return (evaluation owner, containment) of the most contained sequence."""
        owners, containment = self.containment(self.hits(sequence))
        if owners.size == 0:
            return -1, 0.0
        best = int(np.argmax(containment))
        return int(owners[best]), float(containment[best])


@dataclass
class _Window:
    """A corpus line with its index hits, kept until its successor has been read."""

    line: str
    record: SequenceRecord
    hits: np.ndarray
    over: np.ndarray  # owners at or above the threshold in this window alone
    removal: dict[str, Any] | None = None


def _contig(record: SequenceRecord) -> tuple[str, str] | None:
    source = record.meta.get("pretraining_source")
    contig = record.meta.get("source_record_id") or record.chrom
    if source is None or contig is None or record.start is None or record.end is None:
        return None
    return str(source), str(contig)


def _adjacent(previous: SequenceRecord, current: SequenceRecord) -> bool:
    """True when ``current`` continues ``previous`` on the same source record.

    Sampled sources keep only some windows, so only consecutive kept windows that
    touch or overlap form a contiguous span an evaluation sequence can straddle.
    """
    key = _contig(previous)
    if key is None or key != _contig(current):
        return False
    assert previous.start is not None and previous.end is not None and current.start is not None
    return (
        previous.start < current.start <= previous.end
        and previous.end - previous.start == len(previous.sequence)
    )


def _junction_text(index: EvaluationIndex, previous: SequenceRecord, current: SequenceRecord) -> str:
    """The ``2 * (k - 1)`` bases around the cut, holding every k-mer across it."""
    assert previous.end is not None and current.start is not None
    overlap = previous.end - current.start
    if index.k <= 1:
        return ""
    return previous.sequence[-(index.k - 1) :] + current.sequence[overlap : overlap + index.k - 1]


def _straddle_match(
    index: EvaluationIndex,
    previous: _Window,
    current: _Window,
    junction_hits: np.ndarray,
    min_containment: float,
) -> tuple[int, float] | None:
    """Best evaluation sequence reaching the threshold only in the union of two windows.

    Sequences already at the threshold in one window alone are handled by that
    window's own removal and are not counted here.
    """
    if previous.hits.size == 0 and current.hits.size == 0 and junction_hits.size == 0:
        return None
    union = np.union1d(np.union1d(previous.hits, current.hits), junction_hits)
    owners, containment = index.containment(union)
    candidate = (containment >= min_containment) & ~np.isin(
        owners, np.union1d(previous.over, current.over)
    )
    if not candidate.any():
        return None
    best = int(np.argmax(np.where(candidate, containment, -1.0)))
    return int(owners[best]), float(containment[best])


def decontaminate(
    corpus: Path,
    eval_paths: list[Path],
    output: Path,
    manifest_output: Path,
    removed_output: Path,
    *,
    k: int = 31,
    min_containment: float = 0.5,
    eval_splits: tuple[str, ...] = ("validation", "test", "unspecified"),
) -> Manifest:
    if not eval_paths:
        raise ValueError("Decontamination requires at least one --eval JSONL")
    if not 0.0 < min_containment <= 1.0:
        raise ValueError("min_containment must be in (0, 1]")
    corpus_hashes = data_provenance_hashes(corpus, require_manifest=True)
    corpus_manifest_path = find_manifest(corpus)
    assert corpus_manifest_path is not None  # guaranteed by require_manifest
    corpus_manifest = Manifest.read(corpus_manifest_path)

    index = EvaluationIndex(k)
    eval_rows: list[dict[str, Any]] = []
    for path in eval_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation set not found: {path}")
        hashes = data_provenance_hashes(path, require_manifest=True)
        selected = 0
        for row_index, record in enumerate(_iter_jsonl(path)):
            if _split(record) in eval_splits:
                index.add(path.stem, record, row_index)
                selected += 1
        if selected == 0:
            raise ValueError(f"{path} has no records in the checked splits {list(eval_splits)}")
        eval_rows.append({"name": path.stem, **hashes, "n_records_checked": selected})
    index.freeze()

    output.parent.mkdir(parents=True, exist_ok=True)
    removed_output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    tmp_removed = removed_output.with_name(removed_output.name + ".tmp")
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    kept = removed = pairs_checked = straddling_pairs = 0

    def removal(
        record: SequenceRecord, match: tuple[int, float], reason: str, paired: str | None = None
    ) -> dict[str, Any]:
        eval_set, eval_id = index.labels[match[0]]
        row = {
            "record_id": record.record_id,
            "evaluation_set": eval_set,
            "evaluation_record_id": eval_id,
            "containment": round(match[1], 4),
            "reason": reason,
        }
        if paired is not None:
            row["paired_record_id"] = paired
        return row

    # "\n" line endings on every OS, so kept lines stay byte-identical to the input.
    with (
        corpus.open(encoding="utf-8") as source,
        tmp_output.open("w", encoding="utf-8", newline="\n") as kept_handle,
        tmp_removed.open("w", encoding="utf-8", newline="\n") as removed_handle,
    ):

        def flush(window: _Window) -> None:
            nonlocal kept, removed
            if window.removal is not None:
                removed_handle.write(json.dumps(window.removal, sort_keys=True) + "\n")
                reasons[window.removal["reason"]] += 1
                removed += 1
                return
            line = window.line
            kept_handle.write(line if line.endswith("\n") else line + "\n")
            counts[f"modality:{window.record.modality}"] += 1
            counts[f"species:{window.record.species}"] += 1
            kept += 1

        previous: _Window | None = None
        pending: list[tuple[str, SequenceRecord]] = []
        pending_chars = 0

        def process(batch: list[tuple[str, SequenceRecord]]) -> None:
            nonlocal previous, pairs_checked, straddling_pairs
            records = [record for _, record in batch]
            predecessors = [previous.record if previous is not None else None, *records[:-1]]
            # Sequences first, then one junction text per adjacent pair, in one batch.
            joined = [
                left is not None and _adjacent(left, right)
                for left, right in zip(predecessors, records, strict=True)
            ]
            junctions = [
                _junction_text(index, left, right)
                for left, right, flag in zip(predecessors, records, joined, strict=True)
                if flag and left is not None
            ]
            found = index.batch_hits([record.sequence for record in records] + junctions)
            junction_iter = iter(found[len(records) :])
            for (line, record), hits, flag in zip(batch, found, joined, strict=False):
                owners, containment = index.containment(hits)
                current = _Window(line, record, hits, owners[containment >= min_containment])
                if current.over.size:
                    best = int(np.argmax(containment))
                    match = int(owners[best]), float(containment[best])
                    current.removal = removal(record, match, "window")
                if previous is not None:
                    if flag:
                        pairs_checked += 1
                        straddle = _straddle_match(
                            index, previous, current, next(junction_iter), min_containment
                        )
                        if straddle is not None:
                            straddling_pairs += 1
                            for this, other in ((previous, current), (current, previous)):
                                if this.removal is None:
                                    this.removal = removal(
                                        this.record, straddle, "straddle", other.record.record_id
                                    )
                    flush(previous)
                previous = current

        for line in source:
            if not line.strip():
                continue
            record = SequenceRecord.from_json(line)
            pending.append((line, record))
            pending_chars += len(record.sequence)
            if pending_chars >= _BATCH_CHARS:
                process(pending)
                pending, pending_chars = [], 0
        if pending:
            process(pending)
        if previous is not None:
            flush(previous)

    modalities = {key for key in counts if key.startswith("modality:")}
    species = {key for key in counts if key.startswith("species:")}
    if kept == 0 or modalities != {"modality:DNA", "modality:RNA"} or len(species) < 3:
        tmp_output.unlink(missing_ok=True)
        tmp_removed.unlink(missing_ok=True)
        raise ValueError(
            f"Decontamination left {kept} records, modalities={sorted(modalities)}, "
            f"{len(species)} species; the joint corpus needs DNA, RNA, and >= 3 species"
        )
    os.replace(tmp_output, output)
    os.replace(tmp_removed, removed_output)

    manifest = Manifest(
        name=f"{corpus_manifest.name}_decontaminated",
        source_url=None,
        license=corpus_manifest.license,
        version=corpus_manifest.version,
        description=(
            "Joint DNA/RNA pretraining corpus with windows overlapping evaluation "
            "sequences removed."
        ),
        n_records=kept,
        content_sha256=sha256_file(output),
        preprocessing={
            **corpus_manifest.preprocessing,
            "decontamination": {
                "method": "canonical k-mer containment of evaluation sequences (both strands)",
                "k": k,
                "min_containment": min_containment,
                "evaluation_splits": list(eval_splits),
                "straddle_check": (
                    "consecutive windows of the same source record that touch or overlap "
                    "are scored as one span; both are removed when an evaluation sequence "
                    "reaches min_containment only in the union"
                ),
            },
        },
        split_stats={"source_partitions": {"unspecified": kept}, **dict(sorted(counts.items()))},
        extra={
            **corpus_manifest.extra,
            "decontamination": {
                "input_corpus": corpus.name,
                "input_hashes": corpus_hashes,
                "evaluation_sets": eval_rows,
                "n_evaluation_sequences_indexed": len(index.labels),
                "n_evaluation_sequences_shorter_than_k": index.too_short,
                "n_evaluation_kmers_indexed": index.n_kmers,
                "n_input_records": kept + removed,
                "n_removed": removed,
                "n_removed_window": reasons["window"],
                "n_removed_straddle": reasons["straddle"],
                "n_adjacent_pairs_checked": pairs_checked,
                "n_straddling_pairs": straddling_pairs,
                "removed_ids_file": removed_output.name,
                "removed_ids_sha256": sha256_file(removed_output),
            },
        },
    )
    manifest.write(manifest_output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--eval", type=Path, nargs="+", required=True, dest="eval_paths")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument(
        "--removed-out",
        type=Path,
        default=None,
        help="removed-id JSONL (default: next to the manifest, *.removed.jsonl)",
    )
    parser.add_argument("--k", type=int, default=31)
    parser.add_argument("--min-containment", type=float, default=0.5)
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "validation", "test", "unspecified"],
        default=["validation", "test", "unspecified"],
    )
    args = parser.parse_args()
    removed_out = args.removed_out or args.manifest_out.with_name(
        args.manifest_out.stem + ".removed.jsonl"
    )
    manifest = decontaminate(
        args.corpus,
        args.eval_paths,
        args.out,
        args.manifest_out,
        removed_out,
        k=args.k,
        min_containment=args.min_containment,
        eval_splits=tuple(args.eval_splits),
    )
    info = manifest.extra["decontamination"]
    print(
        f"Kept {manifest.n_records} of {info['n_input_records']} records "
        f"({info['n_removed']} removed, {info['n_removed_straddle']} of them by straddling "
        f"pairs); sha256={manifest.content_sha256}"
    )


if __name__ == "__main__":
    main()
