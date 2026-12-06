#!/usr/bin/env python3
"""Prepare a real, windowed joint DNA/RNA pretraining JSONL with provenance.

The source-manifest JSON is deliberately explicit.  Each source must be marked
``purpose: pretraining`` and provide its path, modality, species, URL, version,
and license.  Benchmark files should never appear in this manifest.

Sources are processed one at a time and windows are streamed to the output, so
memory holds one FASTA record plus a 16-byte digest per kept window.  For each
source:

* Bases are uppercased (soft-masking is dropped); DNA ``U`` becomes ``T`` and RNA
  ``T`` becomes ``U``.  IUPAC ambiguity codes (R, Y, S, W, K, M, B, D, H, V) and X become
  ``N`` and are counted.  Any other symbol drops an RNA record (counted) and stops the
  run for DNA.  RNA records lose leading
  and trailing ``N``.
* Each record is cut into ``--window`` bases every ``--stride`` bases, so a record
  shorter than the window is one window.  Windows shorter than ``--min-length`` or
  with more than ``--max-n-fraction`` ``N`` are dropped.
* An optional base budget keeps a seeded uniform random subset of the windows:
  ``max_bases`` in the source entry (``null`` = uncapped), else
  ``--default-max-bases-dna`` / ``--default-max-bases-rna``.  Every window gets a key
  from a BLAKE2b hash of its content keyed by ``--sample-seed``; windows are kept in
  key order up to the budget.  A capped source is read twice (count, then write).
* Exact duplicates (modality + sequence) of an already kept window are dropped.

A source entry may carry ``sha256``; it is checked against the file when present. A
missing ``sha256`` means "not verified" (``sha256_declared: null``,
``sha256_verified: false`` in the manifest), not an error. Other fields an entry holds
(for example ``expected_bytes``) are ignored.

Usage (from the repository root)::

    python helix_model/scripts/prepare_joint_corpus.py \
        --sources helix_model/data/pretrain_sources.json \
        --out helix_model/data/processed/joint_dna_rna_pretrain_v1.jsonl \
        --manifest-out helix_model/data/manifests/joint_dna_rna_pretrain_v1.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from helix.data.manifest import Manifest, sha256_file
from helix.data.schema import SequenceRecord

_WHITESPACE = b" \t\r\n\x0b\x0c"
_IUPAC_AMBIGUITY = "RYSWKMBDHVX"  # X: unknown base, used by RNAcentral
_INVALID = 0  # translation-table code for a rejected symbol
_AMBIGUOUS = 1  # translation-table code for an IUPAC ambiguity code (counted, then N)
_INVALID_BYTE = bytes([_INVALID])
_AMBIGUOUS_BYTE = bytes([_AMBIGUOUS])
_READ_HINT = 1 << 20  # bytes of whole FASTA lines normalized per call
# The sampling key histogram has 2**_SAMPLE_BITS bins, so a budget is filled to within
# about 1/2**20 of the source's eligible bases.
_SAMPLE_BITS = 20


def _translation_table(modality: str) -> bytes:
    table = bytearray(256)  # every byte starts as _INVALID
    thymine = "T" if modality == "DNA" else "U"
    for symbol, target in {"A": "A", "C": "C", "G": "G", "N": "N", "T": thymine, "U": thymine}.items():
        table[ord(symbol)] = table[ord(symbol.lower())] = ord(target)
    for symbol in _IUPAC_AMBIGUITY:
        table[ord(symbol)] = table[ord(symbol.lower())] = _AMBIGUOUS
    return bytes(table)


_TABLES = {modality: _translation_table(modality) for modality in ("DNA", "RNA")}


@dataclass
class _Source:
    name: str
    modality: str
    species: str
    source_url: str
    version: str
    license: str
    path: Path
    sha256: str
    max_bases: int | None
    max_bases_origin: str  # "source" (set in the entry) or "default" (CLI default)


@dataclass
class _SourceStats:
    n_source_records: int = 0
    n_source_bases: int = 0
    n_iupac_mapped_to_n: int = 0
    n_rna_records_invalid_dropped: int = 0
    n_rna_terminal_n_trimmed: int = 0
    n_windows_seen: int = 0
    n_windows_too_short: int = 0
    n_windows_n_dropped: int = 0
    n_windows_eligible: int = 0
    n_bases_eligible: int = 0
    n_windows_sampled_out: int = 0
    n_windows_dedup_dropped: int = 0
    n_windows_kept: int = 0
    n_bases_kept: int = 0
    sampled_key_fraction: float = 1.0  # share of the key space kept (1.0 = no sampling)


def _required(source: dict[str, Any], key: str) -> str:
    value = str(source.get(key, "")).strip()
    if not value:
        raise ValueError(f"Source {source.get('name', '<unnamed>')!r} is missing {key}")
    return value


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "record"


def _budget(value: Any, label: str) -> int | None:
    """Validate a base budget: ``None`` (uncapped) or a positive whole number."""
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # JSON 3e9 parses as a float
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer or null, got {value!r}")
    return value


def _source_entry(
    source: dict[str, Any], base_dir: Path, defaults: dict[str, int | None]
) -> _Source:
    name = _required(source, "name")
    purpose = _required(source, "purpose")
    if purpose != "pretraining":
        raise ValueError(
            f"Source {name!r} has purpose={purpose!r}; only pretraining "
            "sources may enter the joint corpus"
        )
    modality = _required(source, "modality").upper()
    if modality not in {"DNA", "RNA"}:
        raise ValueError(f"Source {name!r} modality must be DNA or RNA")
    path = Path(_required(source, "path")).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")
    if "max_bases" in source:  # an explicit null means uncapped
        max_bases, origin = _budget(source["max_bases"], f"{name}.max_bases"), "source"
    else:
        max_bases, origin = defaults[modality], "default"
    return _Source(
        name=name,
        modality=modality,
        species=_required(source, "species"),
        source_url=_required(source, "source_url"),
        version=_required(source, "version"),
        license=_required(source, "license"),
        path=path,
        sha256=str(source.get("sha256") or "").strip().lower(),
        max_bases=max_bases,
        max_bases_origin=origin,
    )


def _open_binary(path: Path) -> IO[bytes]:
    if path.suffix == ".gz":
        # A C-level buffered reader over the gzip stream keeps readlines() fast.
        return io.BufferedReader(gzip.GzipFile(path, "rb"), buffer_size=_READ_HINT)  # type: ignore[arg-type]
    return open(path, "rb")


def _normalize(segment: bytes, modality: str, path: Path, stats: _SourceStats) -> bytes:
    """Map a run of sequence lines to the modality alphabet; IUPAC codes become N."""
    table = _TABLES[modality]
    normalized = segment.translate(table, _WHITESPACE)
    if _INVALID_BYTE in normalized:
        unexpected = sorted(
            chr(byte) for byte in set(segment) if table[byte] == _INVALID and byte not in _WHITESPACE
        )
        raise ValueError(f"Unsupported {modality} symbols in {path.name}: {unexpected}")
    ambiguous = normalized.count(_AMBIGUOUS_BYTE)
    if ambiguous:
        stats.n_iupac_mapped_to_n += ambiguous
        normalized = normalized.replace(_AMBIGUOUS_BYTE, b"N")
    return normalized


def _iter_fasta(path: Path, modality: str, stats: _SourceStats) -> Iterator[tuple[str, bytearray]]:
    """Yield ``(header, normalized sequence)`` one FASTA record at a time.

    Sequence lines are normalized in blocks of whole lines as they are read, so a
    chromosome is held once.  Lines before the first header are ignored.  An RNA record
    with a symbol outside the accepted alphabet is dropped and counted; in DNA it stops
    the run, because dropping would silently remove a whole chromosome.
    """
    header: str | None = None
    sequence = bytearray()
    invalid = False
    with _open_binary(path) as handle:
        while True:
            lines = handle.readlines(_READ_HINT)
            if not lines:
                break
            block = b"".join(lines)
            del lines
            position = 0  # always at a line start
            while position < len(block):
                if block[position] == ord(">"):
                    end = block.find(b"\n", position)
                    end = len(block) if end < 0 else end
                    if header is not None and not invalid:
                        yield header, sequence
                    header = block[position + 1 : end].decode("utf-8", errors="replace").strip()
                    sequence = bytearray()
                    invalid = False
                    position = end + 1
                    continue
                stop = block.find(b"\n>", position)
                stop = len(block) if stop < 0 else stop + 1
                if header is not None and not invalid:
                    try:
                        sequence += _normalize(block[position:stop], modality, path, stats)
                    except ValueError:
                        if modality != "RNA":
                            raise
                        invalid = True
                        sequence = bytearray()
                        stats.n_rna_records_invalid_dropped += 1
                position = stop
    if header is not None and not invalid:
        yield header, sequence


def _window_spans(length: int, window: int, stride: int) -> Iterator[tuple[int, int]]:
    """Window coordinates along one record; the last window ends at the record end."""
    for start in range(0, length, stride):
        end = min(start + window, length)
        yield start, end
        if end >= length:
            return


def _candidate_windows(
    source: _Source, window: int, stride: int, stats: _SourceStats
) -> Iterator[tuple[str, int, int, bytes]]:
    """Yield ``(record id, start, end, bases)`` for every window, in file order."""
    for index, (header, sequence) in enumerate(_iter_fasta(source.path, source.modality, stats)):
        stats.n_source_records += 1
        stats.n_source_bases += len(sequence)
        raw_id = header.split()[0] if header else f"record{index}"
        offset = 0
        if source.modality == "RNA":
            # Terminal N carries no transcript signal. Coordinates stay in the record frame.
            trimmed = sequence.strip(b"N")
            if len(trimmed) != len(sequence):
                offset = len(sequence) - len(sequence.lstrip(b"N")) if trimmed else 0
                stats.n_rna_terminal_n_trimmed += len(sequence) - len(trimmed)
                sequence = trimmed
        with memoryview(sequence) as view:
            for start, end in _window_spans(len(sequence), window, stride):
                yield raw_id, offset + start, offset + end, view[start:end].tobytes()


def _eligible_windows(
    source: _Source,
    *,
    window: int,
    stride: int,
    min_length: int,
    max_n_fraction: float,
    stats: _SourceStats,
) -> Iterator[tuple[str, int, int, bytes, bytes]]:
    """Yield windows passing the length and N filters, with their 16-byte digest."""
    prefix = hashlib.blake2b(f"{source.modality}:".encode("ascii"), digest_size=16)
    for raw_id, start, end, bases in _candidate_windows(source, window, stride, stats):
        stats.n_windows_seen += 1
        if len(bases) < min_length:
            stats.n_windows_too_short += 1
            continue
        if bases.count(b"N") > max_n_fraction * len(bases):
            stats.n_windows_n_dropped += 1
            continue
        stats.n_windows_eligible += 1
        stats.n_bases_eligible += len(bases)
        digest = prefix.copy()
        digest.update(bases)
        yield raw_id, start, end, bases, digest.digest()


def _sample_bin(digest: bytes, seed_key: bytes) -> int:
    """Seeded pseudo-random key of a window's content, as a histogram bin."""
    key = hashlib.blake2b(digest, digest_size=8, key=seed_key).digest()
    return int.from_bytes(key, "big") >> (64 - _SAMPLE_BITS)


class _JsonlWriter:
    """Append records as "\\n"-terminated JSON lines and hash the bytes written."""

    def __init__(self, handle: IO[bytes]):
        self.handle = handle
        self.sha256 = hashlib.sha256()
        self.n_records = 0

    def write(self, record: SequenceRecord) -> None:
        line = (record.to_json() + "\n").encode("utf-8")
        self.sha256.update(line)
        self.handle.write(line)
        self.n_records += 1


def _process_source(
    source: _Source,
    writer: _JsonlWriter,
    seen: set[bytes],
    *,
    window: int,
    stride: int,
    min_length: int,
    max_n_fraction: float,
    sample_seed: int,
) -> _SourceStats:
    stats = _SourceStats()

    def scan(counts: _SourceStats) -> Iterator[tuple[str, int, int, bytes, bytes]]:
        return _eligible_windows(
            source,
            window=window,
            stride=stride,
            min_length=min_length,
            max_n_fraction=max_n_fraction,
            stats=counts,
        )

    seed_key = sample_seed.to_bytes(8, "little")
    threshold: int | None = None  # keep windows whose key bin is below this
    scan_stats = stats
    if source.max_bases is not None:
        # Pass 1: bases per key bin. Content keys make the subset independent of
        # file order, and duplicates share a key, so sampling commutes with dedup.
        histogram = np.zeros(1 << _SAMPLE_BITS, dtype=np.int64)
        for *_, bases, digest in scan(stats):
            histogram[_sample_bin(digest, seed_key)] += len(bases)
        if stats.n_bases_eligible > source.max_bases:
            threshold = int(np.searchsorted(np.cumsum(histogram), source.max_bases, side="right"))
            stats.sampled_key_fraction = threshold / histogram.size
        del histogram
        scan_stats = _SourceStats()  # pass 2 repeats the filter counts; compared below

    record_prefix = _safe_name(source.name)
    for raw_id, start, end, bases, digest in scan(scan_stats):
        if threshold is not None and _sample_bin(digest, seed_key) >= threshold:
            stats.n_windows_sampled_out += 1
            continue
        if digest in seen:
            stats.n_windows_dedup_dropped += 1
            continue
        seen.add(digest)
        writer.write(
            SequenceRecord(
                sequence=bases.decode("ascii"),
                modality=source.modality,
                species=source.species,
                chrom=raw_id if source.modality == "DNA" else None,
                start=start,
                end=end,
                record_id=f"{record_prefix}:{_safe_name(raw_id)}:{start}-{end}",
                meta={
                    "pretraining_source": source.name,
                    "source_record_id": raw_id,
                    "source_version": source.version,
                },
            )
        )
        stats.n_windows_kept += 1
        stats.n_bases_kept += len(bases)
    if scan_stats is not stats and (scan_stats.n_windows_eligible, scan_stats.n_bases_eligible) != (
        stats.n_windows_eligible,
        stats.n_bases_eligible,
    ):
        raise RuntimeError(f"{source.path} changed between the counting and writing passes")
    return stats


def prepare(
    source_manifest: Path,
    output: Path,
    manifest_output: Path,
    *,
    window: int,
    stride: int,
    min_length: int,
    max_n_fraction: float = 0.05,
    sample_seed: int = 0,
    default_max_bases_dna: int | None = None,
    default_max_bases_rna: int | None = None,
) -> Manifest:
    spec = json.loads(source_manifest.read_text(encoding="utf-8"))
    name = str(spec.get("name", "")).strip()
    sources = spec.get("sources")
    if not name or not isinstance(sources, list) or not sources:
        raise ValueError("Source manifest requires a name and a non-empty sources list")
    if window < min_length or stride < 1:
        raise ValueError("window must be >= min_length and stride must be positive")
    if not 0.0 <= max_n_fraction <= 1.0:
        raise ValueError("max_n_fraction must be in [0, 1]")
    if not 0 <= sample_seed < 2**64:
        raise ValueError("sample_seed must be in [0, 2**64)")
    defaults = {
        "DNA": _budget(default_max_bases_dna, "default_max_bases_dna"),
        "RNA": _budget(default_max_bases_rna, "default_max_bases_rna"),
    }

    # Check every entry and checksum before the long streaming pass.
    entries = [_source_entry(source, source_manifest.parent, defaults) for source in sources]
    checksums = []
    for entry in entries:
        checksum = sha256_file(entry.path)
        if entry.sha256 and checksum != entry.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {entry.name}: expected={entry.sha256}, actual={checksum}"
            )
        checksums.append(checksum)

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")
    seen: set[bytes] = set()  # digests of kept windows, across all sources
    counts: Counter[str] = Counter()
    source_rows: list[dict[str, Any]] = []
    totals = _SourceStats()
    try:
        # Binary mode: "\n" line endings and the same SHA-256 on every OS.
        with tmp_output.open("wb") as handle:
            writer = _JsonlWriter(handle)
            for entry, checksum in zip(entries, checksums, strict=True):
                stats = _process_source(
                    entry,
                    writer,
                    seen,
                    window=window,
                    stride=stride,
                    min_length=min_length,
                    max_n_fraction=max_n_fraction,
                    sample_seed=sample_seed,
                )
                if stats.n_windows_kept:
                    counts[f"modality:{entry.modality}"] += stats.n_windows_kept
                    counts[f"species:{entry.species}"] += stats.n_windows_kept
                totals.n_iupac_mapped_to_n += stats.n_iupac_mapped_to_n
                totals.n_rna_records_invalid_dropped += stats.n_rna_records_invalid_dropped
                totals.n_windows_dedup_dropped += stats.n_windows_dedup_dropped
                source_rows.append(
                    {
                        "name": entry.name,
                        "path": entry.path.name,
                        "modality": entry.modality,
                        "species": entry.species,
                        "source_url": entry.source_url,
                        "version": entry.version,
                        "license": entry.license,
                        "sha256": checksum,
                        "sha256_declared": entry.sha256 or None,
                        "sha256_verified": bool(entry.sha256),
                        "max_bases": entry.max_bases,
                        "max_bases_origin": entry.max_bases_origin,
                        **asdict(stats),
                    }
                )
                print(
                    f"{entry.name}: kept {stats.n_windows_kept} of {stats.n_windows_seen} windows "
                    f"({stats.n_bases_kept} bases)",
                    file=sys.stderr,
                    flush=True,
                )

        modalities = {modality for modality in ("DNA", "RNA") if counts[f"modality:{modality}"]}
        if modalities != {"DNA", "RNA"}:
            raise ValueError(f"Joint corpus must contain both DNA and RNA, observed={modalities}")
        species = {key for key in counts if key.startswith("species:")}
        if len(species) < 3:
            raise ValueError(
                "Species-grouped train/validation/test splitting requires at least three "
                "source-level species groups"
            )
    except BaseException:
        tmp_output.unlink(missing_ok=True)
        raise
    os.replace(tmp_output, output)

    manifest = Manifest(
        name=name,
        source_url=None,
        license="mixed; see extra.sources",
        version=str(spec.get("version", "")).strip() or None,
        description=(
            "Windowed, N-filtered, budget-sampled, exact-deduplicated joint DNA/RNA "
            "pretraining corpus."
        ),
        n_records=writer.n_records,
        content_sha256=writer.sha256.hexdigest(),
        preprocessing={
            "window": window,
            "stride": stride,
            "min_length": min_length,
            "max_n_fraction": max_n_fraction,
            "sample_seed": sample_seed,
            "default_max_bases": defaults,
            "normalization": (
                "uppercase; DNA U->T; RNA T->U; IUPAC R,Y,S,W,K,M,B,D,H,V and X->N; "
                "other symbols: RNA record dropped, DNA rejected; RNA leading/trailing N trimmed"
            ),
            "n_filter": "drop windows with more than max_n_fraction N",
            "sampling": (
                "per-source base budget (max_bases, else the modality default; null = "
                "uncapped): keep windows whose BLAKE2b content key (keyed by sample_seed) "
                f"falls in the lowest of 2**{_SAMPLE_BITS} key bins that fit the budget"
            ),
            "deduplication": "exact modality+sequence BLAKE2b-128 against all kept windows",
            "source_manifest_sha256": sha256_file(source_manifest),
        },
        split_stats={
            "source_partitions": {"unspecified": writer.n_records},
            **dict(sorted(counts.items())),
        },
        extra={
            "sources": source_rows,
            "duplicates_removed": totals.n_windows_dedup_dropped,
            "iupac_mapped_to_n": totals.n_iupac_mapped_to_n,
            "rna_records_invalid_dropped": totals.n_rna_records_invalid_dropped,
            "evaluation_corpora_included": False,
        },
    )
    manifest.write(manifest_output)
    return manifest


def _budget_arg(text: str) -> int:
    """argparse type for a base budget; accepts 250000000 or 2.5e8."""
    try:
        value = float(text) if any(char in text for char in ".eE") else int(text)
        budget = _budget(value, "budget")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    assert budget is not None
    return budget


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=4094)
    parser.add_argument("--stride", type=int, default=4094)
    parser.add_argument("--min-length", type=int, default=16)
    parser.add_argument(
        "--max-n-fraction",
        type=float,
        default=0.05,
        help="drop windows with a larger fraction of N (default 0.05)",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=0, help="seed for budget sampling (default 0)"
    )
    parser.add_argument(
        "--default-max-bases-dna",
        type=_budget_arg,
        default=None,
        help="base budget for DNA sources without max_bases (default: uncapped)",
    )
    parser.add_argument(
        "--default-max-bases-rna",
        type=_budget_arg,
        default=None,
        help="base budget for RNA sources without max_bases (default: uncapped)",
    )
    args = parser.parse_args()
    manifest = prepare(
        args.sources,
        args.out,
        args.manifest_out,
        window=args.window,
        stride=args.stride,
        min_length=args.min_length,
        max_n_fraction=args.max_n_fraction,
        sample_seed=args.sample_seed,
        default_max_bases_dna=args.default_max_bases_dna,
        default_max_bases_rna=args.default_max_bases_rna,
    )
    print(
        f"Prepared {manifest.n_records} real DNA/RNA windows; "
        f"sha256={manifest.content_sha256}"
    )


if __name__ == "__main__":
    main()
