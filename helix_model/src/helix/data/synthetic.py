"""Synthetic DNA/RNA corpus with controllable, *learnable* structure.

The generator plants a small set of consensus motifs and makes the **function**
label a deterministic function of which motifs are present, while **species**
injects a nuisance base-composition bias. This gives every HELIX objective real
signal to fit on CPU in seconds:

    * MLM              — ordinary sequence reconstruction,
    * motif presence   — multi-label detection of the planted motifs,
    * SupCon           — cluster by function across species,
    * domain-adversarial — remove the species base-composition nuisance,
    * synonymous shuffle positives — a fraction of records are coding.

It is deliberately not biology; it is a fixture that exercises the full pipeline
and lets overfit tests confirm the model can learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from helix.data.schema import SequenceRecord

_DNA = np.array(list("ACGT"))


@dataclass
class SyntheticSpec:
    n_records: int = 256
    n_motif_types: int = 8
    n_species: int = 4
    n_functions: int = 4
    motifs_per_function: int = 2
    length_range: tuple[int, int] = (64, 160)
    motif_length_range: tuple[int, int] = (6, 10)
    rna_fraction: float = 0.3
    coding_fraction: float = 0.2
    seed: int = 0


def _random_motifs(spec: SyntheticSpec, rng: np.random.Generator) -> list[str]:
    lo, hi = spec.motif_length_range
    motifs = []
    for _ in range(spec.n_motif_types):
        length = int(rng.integers(lo, hi + 1))
        motifs.append("".join(rng.choice(_DNA, size=length)))
    return motifs


def _species_bias(n_species: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Per-species base-composition distributions (the nuisance domain signal)."""
    biases = []
    for _ in range(n_species):
        alpha = rng.uniform(0.5, 3.0, size=4)
        biases.append(alpha / alpha.sum())
    return biases


def generate_synthetic_records(spec: SyntheticSpec | None = None, **overrides) -> list[SequenceRecord]:
    """Generate a list of :class:`SequenceRecord` following ``spec``."""
    spec = spec or SyntheticSpec()
    if overrides:
        spec = SyntheticSpec(**{**spec.__dict__, **overrides})
    rng = np.random.default_rng(spec.seed)

    motifs = _random_motifs(spec, rng)
    species_bias = _species_bias(spec.n_species, rng)
    # Each function is defined by a fixed subset of motif types.
    function_motifs: list[list[int]] = []
    for _ in range(spec.n_functions):
        chosen = rng.choice(
            spec.n_motif_types,
            size=min(spec.motifs_per_function, spec.n_motif_types),
            replace=False,
        )
        function_motifs.append(sorted(int(c) for c in chosen))

    records: list[SequenceRecord] = []
    lo, hi = spec.length_range
    for i in range(spec.n_records):
        species = int(rng.integers(0, spec.n_species))
        function = int(rng.integers(0, spec.n_functions))
        is_rna = rng.random() < spec.rna_fraction
        coding = (not is_rna) and (rng.random() < spec.coding_fraction)

        length = int(rng.integers(lo, hi + 1))
        if coding:
            length = (length // 3) * 3  # keep a clean reading frame

        # Background sampled from the species-specific composition (nuisance signal).
        bg = rng.choice(_DNA, size=length, p=species_bias[species])
        seq = list("".join(bg))

        # Plant the motifs that define this function at random positions.
        present = function_motifs[function]
        for m in present:
            motif = motifs[m]
            if len(motif) >= length:
                continue
            pos = int(rng.integers(0, length - len(motif) + 1))
            seq[pos : pos + len(motif)] = list(motif)

        seq_str = "".join(seq)
        if is_rna:
            seq_str = seq_str.replace("T", "U")
        if coding:
            seq_str = "ATG" + seq_str[3:]  # start codon for realism

        records.append(
            SequenceRecord(
                sequence=seq_str,
                modality="RNA" if is_rna else "DNA",
                strand="+",
                species=f"species_{species}",
                condition=None,
                function_label=f"func_{function}",
                ortholog_group=f"orth_{function}",  # same function -> cross-species positives
                motif_labels=present,
                meta={"coding": coding},
                record_id=f"synthetic_{i}",
            )
        )
    return records


def synthetic_motif_consensus(spec: SyntheticSpec | None = None) -> list[str]:
    """Return the planted consensus motifs (for interpretability ground-truth checks)."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    return _random_motifs(spec, rng)
