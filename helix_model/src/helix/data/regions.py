"""Per-base genomic region labels from gene annotation (GTF), for the region teacher.

Each base of a DNA window gets one class: the highest-precedence annotated feature that
covers it on either strand (the labels are strand-agnostic, so a reverse-complemented
window only reverses them). Precedence, low to high: intergenic < intron < non-coding
exon < UTR < CDS. A transcript's span counts as intron wherever no exon covers it.

Labels are stored per record as a run-length list ``meta["regions"] = [[class, length],
...]`` covering the whole record sequence, so the corpus JSONL stays small. Records
without annotation (RNA, species without a GTF, unmapped contigs) have no
``meta["regions"]`` and contribute no region targets.
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

REGION_CLASSES = ("intergenic", "intron", "ncrna_exon", "utr", "cds")
INTERGENIC, INTRON, NCRNA_EXON, UTR, CDS = range(len(REGION_CLASSES))

# GTF feature -> class painted over its span (transcripts first, so exons overwrite them).
_UTR_FEATURES = {"UTR", "five_prime_utr", "three_prime_utr", "5UTR", "3UTR"}
_TRANSCRIPT_ID = re.compile(r'transcript_id "([^"]+)"')
_BIOTYPE = re.compile(r'transcript_biotype "([^"]+)"')


def encode_runs(labels: np.ndarray) -> list[list[int]]:
    """Run-length encode a 1-D integer array as ``[[value, length], ...]``."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [labels.size]]))
    return [[int(labels[s]), int(n)] for s, n in zip(starts, lengths, strict=True)]


def decode_runs(runs: Iterable[Iterable[int]], length: int | None = None) -> np.ndarray | None:
    """Inverse of :func:`encode_runs`; ``None`` when the runs do not cover ``length``."""
    values, counts = [], []
    for value, count in runs:
        if count < 0 or not 0 <= value < len(REGION_CLASSES):
            return None
        values.append(value)
        counts.append(count)
    out = np.repeat(np.asarray(values, dtype=np.int64), np.asarray(counts, dtype=np.int64))
    if length is not None and out.shape[0] != length:
        return None
    return out


def iter_gtf_features(path: str | Path) -> Iterator[tuple[str, int, int, int]]:
    """Yield ``(chrom, start0, end0, class)`` per relevant GTF line (0-based, half-open).

    Transcripts are painted as intron, exons of non-protein-coding transcripts as
    non-coding exon, exons of protein-coding transcripts as UTR (CDS lines then
    overwrite their coding part), UTR lines as UTR and CDS lines as CDS. Painting
    in the yielded order would be wrong; :func:`paint_chromosomes` sorts by class.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    coding: dict[str, bool] = {}
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, feature, start, end, attrs = parts[0], parts[2], parts[3], parts[4], parts[8]
            s0, e0 = int(start) - 1, int(end)
            if e0 <= s0:
                continue
            if feature == "transcript":
                biotype = _BIOTYPE.search(attrs)
                tid = _TRANSCRIPT_ID.search(attrs)
                if tid:
                    coding[tid.group(1)] = bool(biotype) and biotype.group(1) == "protein_coding"
                yield chrom, s0, e0, INTRON
            elif feature == "exon":
                tid = _TRANSCRIPT_ID.search(attrs)
                is_coding = coding.get(tid.group(1), False) if tid else False
                yield chrom, s0, e0, UTR if is_coding else NCRNA_EXON
            elif feature in _UTR_FEATURES:
                yield chrom, s0, e0, UTR
            elif feature == "CDS":
                yield chrom, s0, e0, CDS


def paint_chromosomes(
    features: Iterable[tuple[str, int, int, int]], lengths: dict[str, int]
) -> dict[str, np.ndarray]:
    """Per-chromosome uint8 class tracks; higher classes overwrite lower ones.

    ``lengths`` gives each chromosome's length (from the corpus windows); features on
    other chromosomes are ignored and features past a chromosome's end are clipped.
    """
    by_class: dict[int, list[tuple[str, int, int]]] = {}
    for chrom, s0, e0, cls in features:
        if chrom in lengths:
            by_class.setdefault(cls, []).append((chrom, s0, e0))
    tracks = {chrom: np.zeros(n, dtype=np.uint8) for chrom, n in lengths.items()}
    for cls in sorted(by_class):
        for chrom, s0, e0 in by_class[cls]:
            track = tracks[chrom]
            lo, hi = max(0, s0), min(track.shape[0], e0)
            if hi > lo:
                track[lo:hi] = np.maximum(track[lo:hi], cls)
    return tracks
