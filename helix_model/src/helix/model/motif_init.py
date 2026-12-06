"""Knowledge-primed PWM bank: initialise the filter logits from motif databases.

``motif_module.init: database`` replaces the random filter logits with the log of
database position probability matrices (PPMs), so that each primed filter starts as
a known transcription-factor (JASPAR) or RNA-binding-protein (CISBP-RNA, Ray et al.
2013) motif. Thymine and uracil share the fourth one-hot channel, so RNA motifs map
directly.

For a database PPM ``P`` (``w_m x 4``), pseudocount ``c`` and filter width ``W``:

1. ``P'_{j,b} = (P_{j,b} + c) / (1 + 4c)``, so every logit is finite.
2. Width: if ``w_m > W``, keep the ``W`` consecutive rows with the largest total
   information content ``IC_j = 2 + sum_b P'_{j,b} log2 P'_{j,b}`` (leftmost on ties);
   if ``w_m < W``, centre the motif and pad with uniform rows (log-odds 0, so the
   padding adds nothing to the PWM score).
3. Logits ``log P'``. The bank's softmax recovers ``P'`` exactly.

Selection is deterministic. ``n_db = round(init_fraction * K)`` filters are primed,
``round(n_db * init_dna_fraction)`` of them from DNA files and the rest from RNA
files. Within each modality motifs are ranked by the information content of the
fitted matrix (ties by motif id) and taken greedily, at most ``init_max_per_cluster``
per cluster. The cluster is the TF family / RBP group from ``init_cluster_files`` when
given, else the protein name of the MOTIF line, which caps repeated matrices of one
protein. A modality that runs short is topped up from the other; a database that
runs short leaves the remaining filters random. DNA filters come first, then RNA,
then random ones. Each filter's origin is returned and kept on the module, stored in
checkpoint metadata, and named in the motif export.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from helix.config.schema import MotifModuleConfig
from helix.model.motif_module import MotifModule

# helix_model/src/helix/model/motif_init.py -> helix_model
_PACKAGE_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class DatabaseMotif:
    motif_id: str
    name: str
    modality: str  # DNA | RNA
    probs: np.ndarray  # (w_m, 4) after the pseudocount
    source_file: str
    cluster: str


def resolve_motif_path(entry: str | Path) -> Path:
    """Resolve a motif file against the working directory, then the helix_model root."""
    path = Path(entry)
    if path.exists():
        return path
    candidate = _PACKAGE_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Motif database file not found: {entry} (also tried {candidate})"
    )


def _split_entry(entry: str) -> tuple[str | None, str]:
    """``"rna:path"`` -> (``"RNA"``, ``"path"``); a bare path has no declared modality."""
    head, sep, tail = entry.partition(":")
    if sep and head.lower() in {"dna", "rna"}:
        return head.upper(), tail
    return None, entry


def load_cluster_map(paths: list[str]) -> dict[str, str]:
    """Read ``motif_id<TAB>cluster`` TSV files (``#`` comments, optional header)."""
    mapping: dict[str, str] = {}
    for entry in paths:
        for line in resolve_motif_path(entry).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2 or fields[0].lower() in {"motif_id", "id"}:
                continue
            mapping[fields[0].strip()] = fields[1].strip()
    return mapping


def apply_pseudocount(probs: np.ndarray, pseudocount: float) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    return (probs + pseudocount) / (1.0 + 4.0 * pseudocount)


def row_information_content(probs: np.ndarray) -> np.ndarray:
    """Per-row information content in bits against a uniform background."""
    p = np.clip(probs, 1e-12, 1.0)
    return 2.0 + (p * np.log2(p)).sum(axis=1)


def fit_to_width(probs: np.ndarray, width: int) -> tuple[np.ndarray, int]:
    """Trim to the max-IC window or centre-pad with uniform rows; return (matrix, offset).

    ``offset`` is the motif row placed at filter row 0: the window start when
    trimming, or minus the left padding when padding.
    """
    length = probs.shape[0]
    if length >= width:
        ic = row_information_content(probs)
        sums = np.convolve(ic, np.ones(width), mode="valid")  # (length - width + 1,)
        start = int(np.argmax(sums))
        return probs[start : start + width].copy(), start
    left = (width - length) // 2
    right = width - length - left
    uniform = np.full((1, 4), 0.25)
    fitted = np.concatenate([np.repeat(uniform, left, 0), probs, np.repeat(uniform, right, 0)])
    return fitted, -left


def load_motif_database(
    entries: list[str],
    *,
    pseudocount: float,
    cluster_map: dict[str, str] | None = None,
) -> list[DatabaseMotif]:
    """Parse MEME files; the modality is the entry prefix or the file's alphabet."""
    from helix.interpret.pwm import read_meme

    cluster_map = cluster_map or {}
    motifs: list[DatabaseMotif] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        declared, raw_path = _split_entry(str(entry))
        path = resolve_motif_path(raw_path)
        for pwm in read_meme(path):
            modality = declared or ("RNA" if pwm.meta["alphabet"] == "ACGU" else "DNA")
            key = (modality, pwm.meta["id"])
            if key in seen:
                continue  # the same matrix listed in two files
            seen.add(key)
            name = pwm.meta.get("alt") or pwm.meta["id"]
            motifs.append(
                DatabaseMotif(
                    motif_id=pwm.meta["id"],
                    name=name,
                    modality=modality,
                    probs=apply_pseudocount(pwm.probs, pseudocount),
                    source_file=path.name,
                    cluster=cluster_map.get(pwm.meta["id"], name.upper()),
                )
            )
    return motifs


def rank_motifs(motifs: list[DatabaseMotif], width: int) -> list[dict[str, Any]]:
    """Fit every motif to ``width`` and rank by fitted IC (descending), then by id."""
    ranked: list[dict[str, Any]] = []
    for motif in motifs:
        fitted, offset = fit_to_width(motif.probs, width)
        ranked.append(
            {
                "motif": motif,
                "fitted": fitted,
                "offset": offset,
                "information_content": float(row_information_content(fitted).sum()),
            }
        )
    ranked.sort(key=lambda item: (-item["information_content"], item["motif"].motif_id))
    return ranked


def select_motifs(
    motifs: list[DatabaseMotif],
    *,
    n_dna: int,
    n_rna: int,
    width: int,
    max_per_cluster: int,
) -> list[dict[str, Any]]:
    """Deterministic selection: IC rank, a per-cluster cap, DNA:RNA quota with top-up."""
    pools = {
        modality: rank_motifs([m for m in motifs if m.modality == modality], width)
        for modality in ("DNA", "RNA")
    }
    used: dict[tuple[str, str], int] = {}
    taken: set[int] = set()

    def take(modality: str, count: int) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        for item in pools[modality]:
            if len(chosen) >= count:
                break
            if id(item) in taken:
                continue
            key = (modality, item["motif"].cluster)
            if max_per_cluster > 0 and used.get(key, 0) >= max_per_cluster:
                continue
            used[key] = used.get(key, 0) + 1
            taken.add(id(item))
            chosen.append(item)
        return chosen

    dna = take("DNA", n_dna)
    rna = take("RNA", n_rna)
    # Top up a short modality from the other, so the primed count is kept if possible.
    dna += take("DNA", n_dna + n_rna - len(dna) - len(rna))
    rna += take("RNA", n_dna + n_rna - len(dna) - len(rna))
    return dna + rna


def initialize_pwm_bank(module: MotifModule, config: MotifModuleConfig) -> list[dict]:
    """Prime ``module.filter_logits`` from the configured databases; return filter origins."""
    n_filters, width = config.n_filters, config.filter_width
    n_db = int(round(config.init_fraction * n_filters))
    n_dna = int(round(n_db * config.init_dna_fraction))
    motifs = load_motif_database(
        config.init_motif_files,
        pseudocount=config.pwm_pseudocount,
        cluster_map=load_cluster_map(config.init_cluster_files),
    )
    selected = select_motifs(
        motifs,
        n_dna=n_dna,
        n_rna=n_db - n_dna,
        width=width,
        max_per_cluster=config.init_max_per_cluster,
    )
    logits = module.filter_logits
    sources: list[dict] = []
    with torch.no_grad():
        for index, item in enumerate(selected):
            motif: DatabaseMotif = item["motif"]
            mat = item["fitted"]
            if config.init_shuffle_columns:
                rng = np.random.default_rng(int(config.init_shuffle_seed) + index)
                if motif.probs.shape[0] <= width:
                    perm = rng.permutation(motif.probs.shape[0])
                    mat, _ = fit_to_width(motif.probs[perm], width)
                else:
                    perm = rng.permutation(mat.shape[0])
                    mat = mat[perm].copy()
            fitted = torch.as_tensor(np.log(mat), dtype=logits.dtype)
            logits[index].copy_(fitted.to(logits.device))
            src_record: dict[str, Any] = {
                "filter": index,
                "source": "database_column_shuffled" if config.init_shuffle_columns else "database",
                "motif_id": motif.motif_id,
                "name": motif.name,
                "modality": motif.modality,
                "file": motif.source_file,
                "cluster": motif.cluster,
                "motif_width": int(motif.probs.shape[0]),
                "offset": int(item["offset"]),
                "information_content": round(float(row_information_content(mat).sum()), 6),
            }
            if config.init_shuffle_columns:
                src_record["shuffle_seed"] = int(config.init_shuffle_seed) + index
            sources.append(src_record)
    for index in range(len(selected), n_filters):
        sources.append({"filter": index, "source": "random"})
    module.filter_sources = sources
    return sources
