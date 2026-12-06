"""Boundary-vs-biology alignment: are learned chunk boundaries enriched at features?

No training is involved. A trained tokenizer segments sequences from an annotated
source, and the learned boundaries are tested for enrichment within ``+/- w`` bp of
annotated feature edges against two nulls.

Coordinates. Edge ``e`` of a window of ``n`` bases is the gap between bases ``e - 1``
and ``e`` (0-based), so an exon ``[s, e)`` has edges ``s`` and ``e``. A learned
boundary at token ``t`` (``[CLS]`` is token 0, so base ``i`` is token ``i + 1``) opens a
segment at base ``t - 1``, i.e. it is edge ``t - 1``. Only the interior edges
``1 .. n - 1`` are scored; the two window ends are not boundaries of the biology.

Statistic. With ``B`` the pooled learned boundaries of all windows and ``near_f(e)``
true when some edge of feature ``f`` lies within ``w`` of ``e``, the observed value is
the fraction ``O_f = |{b in B : near_f(b)}| / |B|``. Each of ``R`` null replicates
recomputes it on surrogate boundaries:

(a) **shift**: each window's boundaries are circularly shifted by one uniform offset
    over the interior edges, ``b -> ((b - 1 + s) mod (n - 1)) + 1``, which keeps their
    count and spacing;
(b) **composition**: each boundary is replaced by a uniform draw among the interior
    edges, pooled over all windows, whose local G+C fraction (``+/- h`` bases) falls
    in the same quantile bin, which keeps the count and the base composition. With
    ``composition_pool="window"`` the draw stays inside the boundary's own window;
    local G+C is autocorrelated over ``h`` bases, so that variant tends to redraw
    near the original boundary and is conservative.

Reported per feature and null: the null mean and SD, ``z = (O - mean) / SD``, the
empirical one-sided p value ``(1 + #{null >= O}) / (1 + R)`` and the fold enrichment
``O / mean``. ``coverage`` is the share of interior edges near the feature, the value
expected for uniformly placed boundaries.

Feature sources: a GTF (splice donors and acceptors, exon starts and ends in
transcript orientation, transcription start sites), RNA secondary structure
(stem/loop transitions from BEACON pairing labels or dot-bracket strings), and an
optional log-odds scan of MEME motifs in pure NumPy (``tfbs_edge``: both ends of each
hit, with a p-value threshold from the exact score distribution).
"""

from __future__ import annotations

import gzip
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GENOME_FEATURES = ("splice_donor", "splice_acceptor", "exon_start", "exon_end", "tss")
STRUCTURE_FEATURES = ("stem_loop", "stem_start", "stem_end")
MOTIF_FEATURE = "tfbs_edge"
_BASE_INDEX = np.full(256, 4, dtype=np.int64)  # A C G T/U -> 0..3, anything else -> 4
for _char, _value in (("A", 0), ("C", 1), ("G", 2), ("T", 3), ("U", 3)):
    _BASE_INDEX[ord(_char)] = _value
    _BASE_INDEX[ord(_char.lower())] = _value


@dataclass
class Window:
    window_id: str
    sequence: str
    modality: str = "DNA"
    chrom: str | None = None
    start: int = 0  # genomic coordinate of base 0
    # feature -> edges relative to the window (may lie up to the margin outside it)
    features: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.sequence)


def base_indices(sequence: str) -> np.ndarray:
    """A/C/G/T(U) -> 0..3 and every other symbol -> 4."""
    return _BASE_INDEX[np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)]


def _open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


# ---------------------------------------------------------------- FASTA / GTF --
def iter_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield ``(name, uppercase sequence)``; the name is the header's first token."""
    name: str | None = None
    chunks: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks).upper()
                name = line[1:].split(None, 1)[0] if line[1:].strip() else ""
                chunks = []
            elif name is not None:
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks).upper()


def read_fasta(
    path: str | Path, names: set[str] | None = None, max_records: int | None = None
) -> dict[str, str]:
    """Read records (only ``names`` when given), stopping after ``max_records``."""
    out: dict[str, str] = {}
    for name, sequence in iter_fasta(path):
        if names is not None and name not in names:
            continue
        out[name] = sequence
        if (max_records is not None and len(out) >= max_records) or (
            names is not None and len(out) == len(names)
        ):
            break
    return out


@dataclass
class Transcript:
    transcript_id: str
    chrom: str
    strand: str
    exons: list[tuple[int, int]]  # 0-based half-open, sorted by start


def _attribute(attributes: str, key: str) -> str | None:
    marker = f'{key} "'
    start = attributes.find(marker)
    if start < 0:
        return None
    start += len(marker)
    end = attributes.find('"', start)
    return attributes[start:end] if end >= 0 else None


def read_gtf_transcripts(
    path: str | Path, chroms: set[str] | None = None, biotype: str | None = None
) -> dict[str, list[Transcript]]:
    """Group GTF ``exon`` lines into transcripts per chromosome."""
    grouped: dict[tuple[str, str], Transcript] = {}
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            chrom = fields[0]
            if chroms is not None and chrom not in chroms:
                continue
            attributes = fields[8]
            if biotype is not None and _attribute(attributes, "transcript_biotype") not in {
                biotype, None
            }:
                continue
            transcript_id = _attribute(attributes, "transcript_id")
            if transcript_id is None:
                continue
            key = (chrom, transcript_id)
            if key not in grouped:
                grouped[key] = Transcript(transcript_id, chrom, fields[6], [])
            grouped[key].exons.append((int(fields[3]) - 1, int(fields[4])))
    by_chrom: dict[str, list[Transcript]] = {}
    for transcript in grouped.values():
        transcript.exons.sort()
        by_chrom.setdefault(transcript.chrom, []).append(transcript)
    for transcripts in by_chrom.values():
        transcripts.sort(key=lambda tx: (tx.exons[0][0], tx.transcript_id))
    return by_chrom


def transcript_feature_edges(transcripts: list[Transcript]) -> dict[str, np.ndarray]:
    """Sorted unique feature edges of one chromosome, in transcript orientation.

    For exons ``(s_i, e_i)`` in genomic order: on ``+`` an intron ``[e_i, s_{i+1})`` has
    its donor at ``e_i`` and acceptor at ``s_{i+1}``, exons start at ``s_i`` and end at
    ``e_i``, and the TSS is ``s_0``. On ``-`` the roles swap: donors at ``s_{i+1}``,
    acceptors at ``e_i``, exon starts at ``e_i``, exon ends at ``s_i``, TSS at the last
    ``e``.
    """
    edges: dict[str, list[int]] = {name: [] for name in GENOME_FEATURES}
    for tx in transcripts:
        starts = [s for s, _ in tx.exons]
        ends = [e for _, e in tx.exons]
        if tx.strand == "-":
            edges["exon_start"].extend(ends)
            edges["exon_end"].extend(starts)
            edges["splice_donor"].extend(starts[1:])
            edges["splice_acceptor"].extend(ends[:-1])
            edges["tss"].append(max(ends))
        else:
            edges["exon_start"].extend(starts)
            edges["exon_end"].extend(ends)
            edges["splice_donor"].extend(ends[:-1])
            edges["splice_acceptor"].extend(starts[1:])
            edges["tss"].append(min(starts))
    return {name: np.unique(np.asarray(values, dtype=np.int64)) for name, values in edges.items()}


def sample_genomic_windows(
    chrom_seqs: dict[str, str],
    transcripts: dict[str, list[Transcript]],
    *,
    n_windows: int,
    length: int,
    seed: int = 0,
    max_n_fraction: float = 0.05,
    sampling: str = "genic",
) -> list[Window]:
    """Seeded windows of ``length`` bp from annotated chromosomes.

    ``genic`` draws a transcript uniformly and then a start so the window overlaps it;
    ``uniform`` draws a chromosome by length and a uniform start. Windows with more
    than ``max_n_fraction`` unknown bases, and repeated starts, are redrawn.
    """
    rng = np.random.default_rng(seed)
    chroms = [c for c in chrom_seqs if len(chrom_seqs[c]) >= length and transcripts.get(c)]
    if not chroms:
        raise ValueError("No annotated chromosome is at least one window long")
    pool = [tx for c in chroms for tx in transcripts[c]]
    sizes = np.asarray([len(chrom_seqs[c]) for c in chroms], dtype=np.float64)
    windows: list[Window] = []
    seen: set[tuple[str, int]] = set()
    attempts = 0
    while len(windows) < n_windows and attempts < 50 * n_windows:
        attempts += 1
        if sampling == "genic":
            tx = pool[int(rng.integers(0, len(pool)))]
            chrom = tx.chrom
            lo = tx.exons[0][0] - length // 2
            hi = tx.exons[-1][1] - length // 2
            start = int(rng.integers(lo, max(lo, hi) + 1))
        elif sampling == "uniform":
            chrom = chroms[int(rng.choice(len(chroms), p=sizes / sizes.sum()))]
            start = int(rng.integers(0, len(chrom_seqs[chrom]) - length + 1))
        else:
            raise ValueError("sampling must be 'genic' or 'uniform'")
        start = min(max(0, start), len(chrom_seqs[chrom]) - length)
        if (chrom, start) in seen:
            continue
        sequence = chrom_seqs[chrom][start : start + length]
        if (base_indices(sequence) == 4).mean() > max_n_fraction:
            continue
        seen.add((chrom, start))
        windows.append(
            Window(f"{chrom}:{start}-{start + length}", sequence, "DNA", chrom, start)
        )
    if len(windows) < n_windows:
        raise ValueError(f"Only {len(windows)} of {n_windows} windows passed the N filter")
    return windows


def attach_genomic_features(
    windows: list[Window], edges_by_chrom: dict[str, dict[str, np.ndarray]], margin: int
) -> None:
    """Store, per window, the feature edges within ``margin`` of it (relative coords)."""
    for window in windows:
        chrom_edges = edges_by_chrom.get(window.chrom or "", {})
        for name, edges in chrom_edges.items():
            lo = np.searchsorted(edges, window.start - margin, side="left")
            hi = np.searchsorted(edges, window.start + window.length + margin, side="right")
            window.features[name] = edges[lo:hi] - window.start


# ------------------------------------------------------------ RNA structure --
def paired_mask(structure: list[int] | str) -> np.ndarray:
    """True where a base is paired: labels 1/2 (``(`` / ``)``) or a non-dot bracket."""
    if isinstance(structure, str):
        return np.asarray([char not in ".,:_-" for char in structure], dtype=bool)
    labels = np.asarray(structure, dtype=np.int64)
    return labels > 0


def structure_feature_edges(paired: np.ndarray) -> dict[str, np.ndarray]:
    """Stem/loop transition edges: ``e`` where pairing differs between ``e - 1`` and ``e``."""
    change = np.flatnonzero(paired[1:] != paired[:-1]) + 1
    return {
        "stem_loop": change,
        "stem_start": change[paired[change]],
        "stem_end": change[~paired[change]],
    }


def structure_windows(records: list, length: int) -> list[Window]:
    """Windows from records with pairing labels (``structure`` or ``meta.dot_bracket``)."""
    windows: list[Window] = []
    for index, record in enumerate(records):
        structure = record.structure
        if structure is None:
            structure = record.meta.get("dot_bracket")
        if structure is None:
            continue
        n = min(len(record.sequence), len(structure), length)
        paired = paired_mask(structure)[:n]
        windows.append(
            Window(
                record.record_id or f"record{index}",
                record.sequence[:n].upper(),
                record.modality or "RNA",
                features=structure_feature_edges(paired),
            )
        )
    return windows


# ------------------------------------------------------------ motif scanning --
@dataclass
class ScanMotif:
    motif_id: str
    scores: np.ndarray  # (w, 5) integer log-odds (scale units); column 4 = unknown base
    threshold: int  # hit when the window score >= threshold
    information_content: float


def score_threshold(scores: np.ndarray, pvalue: float) -> int:
    """Smallest integer score ``S`` with ``P(score >= S) <= pvalue`` under a uniform background.

    The exact distribution of the summed integer column scores is built by repeated
    convolution of each column's four equiprobable values (the approach of FIMO).
    """
    columns = scores[:, :4].astype(np.int64)
    low = int(columns.min(axis=1).sum())
    dist = np.ones(1)
    for column in columns:
        shifted = column - column.min()
        step = np.zeros(int(shifted.max()) + 1)
        np.add.at(step, shifted, 0.25)
        dist = np.convolve(dist, step)
    tail = np.cumsum(dist[::-1])[::-1]  # tail[k] = P(score >= low + k)
    passing = np.flatnonzero(tail <= pvalue)
    if passing.size == 0:
        return int(columns.max(axis=1).sum()) + 1  # unreachable: no hits
    return low + int(passing[0])


def prepare_scan_motifs(
    meme_path: str | Path,
    *,
    pvalue: float = 1e-4,
    max_motifs: int = 100,
    pseudocount: float = 0.01,
    scale: float = 100.0,
) -> list[ScanMotif]:
    """Integer log2-odds matrices and p-value thresholds for the top-IC motifs."""
    from helix.interpret.pwm import read_meme
    from helix.model.motif_init import apply_pseudocount, row_information_content

    motifs: list[ScanMotif] = []
    for pwm in read_meme(meme_path):
        probs = apply_pseudocount(pwm.probs, pseudocount)
        logodds = np.round(np.log2(probs / 0.25) * scale).astype(np.int64)
        scores = np.concatenate([logodds, np.full((len(logodds), 1), -10**9)], axis=1)
        motifs.append(
            ScanMotif(
                pwm.meta["id"],
                scores,
                score_threshold(scores, pvalue),
                float(row_information_content(probs).sum()),
            )
        )
    motifs.sort(key=lambda m: (-m.information_content, m.motif_id))
    return motifs[:max_motifs]


def scan_motif_edges(sequence: str, motifs: list[ScanMotif], *, both_strands: bool = True) -> np.ndarray:
    """Edges at both ends of every motif hit (forward and, optionally, reverse strand)."""
    ids = base_indices(sequence)
    edges: list[np.ndarray] = []
    for motif in motifs:
        width = motif.scores.shape[0]
        if ids.shape[0] < width:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(ids, width)  # (n - w + 1, w)
        rows = np.arange(width)
        matrices = [motif.scores]
        if both_strands:
            # Reverse complement: reversed rows, columns A<->T and C<->G (N stays).
            matrices.append(motif.scores[::-1][:, [3, 2, 1, 0, 4]])
        for matrix in matrices:
            totals = matrix[rows[None, :], windows].sum(axis=1)
            starts = np.flatnonzero(totals >= motif.threshold)
            if starts.size:
                edges.extend([starts, starts + width])
    if not edges:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(edges))


# ------------------------------------------------------------- model boundaries --
def model_boundary_edges(
    model, windows: list[Window], data_config, device, *, batch_size: int = 8
) -> list[np.ndarray]:
    """Learned boundary edges (interior, ``1 .. n - 1``) of every window."""
    import torch

    from helix.data.collate import Collator
    from helix.data.dataset import HelixDataset
    from helix.data.schema import SequenceRecord
    from helix.utils.env import inference_autocast

    records = [
        SequenceRecord(
            sequence=w.sequence,
            modality=w.modality,
            strand="+" if w.chrom is not None else None,
            record_id=w.window_id,
        )
        for w in windows
    ]
    dataset = HelixDataset(records, data_config, training=False, apply_masking=False, augment=False)
    if len(dataset) != len(windows):
        raise ValueError("Every window must be at least data.min_length bases long")
    collator = Collator(data_config.pad_to_multiple)
    model.eval()
    out_edges: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = collator([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with inference_autocast(model, device):
                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch.get("modality"),
                    batch.get("strand"),
                    batch.get("aux_tracks"),
                )
            boundaries = out.tokenizer.boundaries.float().cpu().numpy()
            for row in range(boundaries.shape[0]):
                n = windows[start + row].length
                tokens = np.flatnonzero(boundaries[row, 2 : n + 1] > 0.5) + 2
                out_edges.append((tokens - 1).astype(np.int64))
    return out_edges


# ------------------------------------------------------------------ statistics --
def near_mask(n: int, feature_edges: np.ndarray, window: int) -> np.ndarray:
    """``(n + 1,)`` bool over edges ``0..n``: within ``window`` of some feature edge."""
    diff = np.zeros(n + 2, dtype=np.int64)
    edges = np.asarray(feature_edges, dtype=np.int64)
    lo = np.clip(edges - window, 0, n)
    hi = np.clip(edges + window, 0, n)
    keep = (edges + window >= 0) & (edges - window <= n)
    np.add.at(diff, lo[keep], 1)
    np.add.at(diff, hi[keep] + 1, -1)
    return np.cumsum(diff)[: n + 1] > 0


def local_gc(sequence: str, half_window: int) -> np.ndarray:
    """``(n + 1,)`` G+C share of the valid bases in ``[e - h, e + h)``; NaN if none."""
    ids = base_indices(sequence)
    n = ids.shape[0]
    valid = np.concatenate([[0], np.cumsum(ids < 4)])
    gc = np.concatenate([[0], np.cumsum((ids == 1) | (ids == 2))])
    edges = np.arange(n + 1)
    lo = np.clip(edges - half_window, 0, n)
    hi = np.clip(edges + half_window, 0, n)
    counts = valid[hi] - valid[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, (gc[hi] - gc[lo]) / np.maximum(counts, 1), np.nan)


def _null_summary(observed: float, null: np.ndarray) -> dict[str, Any]:
    mean = float(null.mean())
    sd = float(null.std(ddof=1)) if null.size > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        # A null that cannot move (SD at round-off level) has no z score.
        "z": (observed - mean) / sd if sd > 1e-12 else None,
        "p_empirical": float((1 + int((null >= observed).sum())) / (1 + null.size)),
        "fold_enrichment": observed / mean if mean > 0 else None,
    }


def enrichment_statistics(
    windows: list[Window],
    boundaries: list[np.ndarray],
    features: list[str],
    *,
    window: int = 10,
    n_shuffle: int = 100,
    seed: int = 0,
    gc_half_window: int = 25,
    gc_bins: int = 10,
    composition_pool: str = "global",
) -> dict[str, Any]:
    """Observed near-feature fraction of learned boundaries against both nulls.

    All windows are flattened into one edge array, so each null replicate is a few
    vectorised draws: one shift per window, and one uniform draw per boundary within
    its composition-bin pool (all windows, or its own window).
    """
    if composition_pool not in {"global", "window"}:
        raise ValueError("composition_pool must be 'global' or 'window'")
    if len(windows) != len(boundaries):
        raise ValueError("One boundary array is needed per window")
    rng = np.random.default_rng(seed)
    lengths = np.asarray([w.length for w in windows], dtype=np.int64)
    if (lengths < 2).any():
        raise ValueError("Every window needs at least one interior edge")
    bounds = [np.asarray(b, dtype=np.int64) for b in boundaries]
    flat_b = np.concatenate(bounds) if bounds else np.zeros(0, np.int64)
    total = int(flat_b.size)
    if total == 0:
        raise ValueError("The tokenizer produced no interior boundaries to score")
    if int(np.min(flat_b)) < 1 or (flat_b >= np.repeat(lengths, [b.size for b in bounds])).any():
        raise ValueError("Boundaries must be interior edges 1 .. n - 1")
    win_of_b = np.repeat(np.arange(len(windows)), [b.size for b in bounds])
    offsets = np.concatenate([[0], np.cumsum(lengths + 1)[:-1]])  # flat start of each window
    empty = np.zeros(0, dtype=np.int64)
    near = {
        f: [near_mask(int(n), w.features.get(f, empty), window)
            for w, n in zip(windows, lengths, strict=True)]
        for f in features
    }
    flat_near = {f: np.concatenate(masks) for f, masks in near.items()}

    def fraction(flat_index: np.ndarray) -> dict[str, float]:
        return {f: float(flat_near[f][flat_index].mean()) for f in features}

    window_start = offsets[win_of_b]
    observed = fraction(window_start + flat_b)

    # Composition pools: global quantile bins of the local G+C share (NaN -> own bin).
    gc = [local_gc(w.sequence, gc_half_window) for w in windows]
    interior = np.concatenate([g[1:n] for g, n in zip(gc, lengths, strict=True)])
    finite = interior[np.isfinite(interior)]
    cuts = (
        np.unique(np.quantile(finite, np.linspace(0, 1, gc_bins + 1)[1:-1]))
        if finite.size
        else np.zeros(0)
    )
    stride = len(cuts) + 2
    per_window = 1 if composition_pool == "window" else 0
    edge_bins = [
        np.where(np.isfinite(g), np.searchsorted(cuts, g, side="right"), -1) + 1 for g in gc
    ]
    pool_keys = np.concatenate(
        [per_window * i * stride + bins[1:n]
         for i, (bins, n) in enumerate(zip(edge_bins, lengths, strict=True))]
    )
    # Flat edge indices, so a draw from a global pool scores against its own window.
    pool_edges = np.concatenate([start + np.arange(1, n) for start, n in zip(offsets, lengths, strict=True)])
    order = np.argsort(pool_keys, kind="stable")
    pool_keys, pool_edges = pool_keys[order], pool_edges[order]
    b_keys = per_window * win_of_b * stride + np.concatenate(
        [bins[b] for bins, b in zip(edge_bins, bounds, strict=True)]
    )
    pool_start = np.searchsorted(pool_keys, b_keys, side="left")
    pool_size = np.searchsorted(pool_keys, b_keys, side="right") - pool_start  # >= 1

    spans = lengths - 1
    shift_null = {f: np.empty(n_shuffle) for f in features}
    gc_null = {f: np.empty(n_shuffle) for f in features}
    for r in range(n_shuffle):
        shift = rng.integers(0, spans)[win_of_b]
        shifted = (flat_b - 1 + shift) % spans[win_of_b] + 1
        draw = pool_edges[pool_start + (rng.random(total) * pool_size).astype(np.int64)]
        for f, value in fraction(window_start + shifted).items():
            shift_null[f][r] = value
        for f, value in fraction(draw).items():
            gc_null[f][r] = value

    interior_edges = int(spans.sum())
    per_feature: dict[str, Any] = {}
    for f in features:
        covered = sum(int(mask[1:n].sum()) for mask, n in zip(near[f], lengths, strict=True))
        inside = sum(
            int(((edges >= 1) & (edges < n)).sum())
            for edges, n in ((w.features.get(f, empty), n) for w, n in zip(windows, lengths, strict=True))
        )
        per_feature[f] = {
            "observed_fraction": observed[f],
            "n_feature_edges": inside,
            "coverage": covered / max(interior_edges, 1),
            "null_shift": _null_summary(observed[f], shift_null[f]),
            "null_composition": _null_summary(observed[f], gc_null[f]),
        }
    return {
        "features": per_feature,
        "n_windows": len(windows),
        "n_boundaries": total,
        "boundary_rate": total / max(interior_edges, 1),
        "window_bp": window,
        "n_shuffle": n_shuffle,
        "composition_half_window": gc_half_window,
        "composition_bins": int(len(cuts) + 1),
        "composition_pool": composition_pool,
    }


def boundary_alignment(
    windows: list[Window],
    boundary_fn: Callable[[list[Window]], list[np.ndarray]],
    features: list[str],
    **kwargs: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run ``boundary_fn`` on the windows and score enrichment; return (metrics, rows)."""
    boundaries = boundary_fn(windows)
    metrics = enrichment_statistics(windows, boundaries, features, **kwargs)
    rows = [
        {
            "window_id": w.window_id,
            "chrom": w.chrom,
            "start": w.start,
            "length": w.length,
            "boundaries": b.tolist(),
            "features": {f: w.features.get(f, np.zeros(0, np.int64)).tolist() for f in features},
        }
        for w, b in zip(windows, boundaries, strict=True)
    ]
    return metrics, rows
