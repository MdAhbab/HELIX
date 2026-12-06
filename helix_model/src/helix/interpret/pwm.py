"""Position weight matrices and MEME-format import/export.

A :class:`PWM` is a position-probability matrix over A/C/G/T with consensus and
information-content helpers. :func:`write_meme` serialises a list of PWMs in minimal
MEME v4 format so external tools (TOMTOM) can match them to JASPAR/HOCOMOCO.
:func:`read_meme` parses MEME v4/v5 motif files (JASPAR, CISBP-RNA, Ray et al. 2013);
an ``ACGU`` alphabet maps onto the same four columns, since T and U share a channel.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BASES = "ACGT"


@dataclass
class PWM:
    name: str
    probs: np.ndarray  # (w, 4), rows sum to 1
    nsites: int = 20
    meta: dict = field(default_factory=dict)

    def consensus(self) -> str:
        return "".join(_BASES[i] for i in self.probs.argmax(axis=1))

    def information_content(self) -> np.ndarray:
        """Per-position IC in bits: 2 + sum_b p log2 p (uniform background)."""
        p = np.clip(self.probs, 1e-9, 1.0)
        return 2.0 + (p * np.log2(p)).sum(axis=1)

    def total_ic(self) -> float:
        return float(self.information_content().sum())


def pwm_from_counts(counts: np.ndarray, pseudocount: float = 0.5) -> np.ndarray:
    """Convert a (w, 4) count matrix to probabilities with a pseudocount."""
    c = counts.astype(np.float64) + pseudocount
    return c / c.sum(axis=1, keepdims=True)


def logodds_to_probs(logodds: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """Invert log-odds PWM weights back to probabilities (softmax over bases)."""
    bg = np.array([0.25] * 4) if background is None else background
    scores = logodds + np.log(bg)[None, :]
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


def write_meme(
    pwms: list[PWM], path: str | Path, background: list[float] | None = None
) -> Path:
    """Write PWMs to a MEME v4 motif file."""
    bg = background or [0.25, 0.25, 0.25, 0.25]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "MEME version 4",
        "",
        "ALPHABET= ACGT",
        "",
        "strands: + -",
        "",
        "Background letter frequencies",
        f"A {bg[0]:.4f} C {bg[1]:.4f} G {bg[2]:.4f} T {bg[3]:.4f}",
        "",
    ]
    for pwm in pwms:
        w = pwm.probs.shape[0]
        alt = str(pwm.meta.get("alt") or pwm.consensus()).replace(" ", "_")
        lines.append(f"MOTIF {pwm.name} {alt}")
        lines.append(
            f"letter-probability matrix: alength= 4 w= {w} nsites= {pwm.nsites} E= 0"
        )
        for row in pwm.probs:
            lines.append(" ".join(f"{max(v, 0.0):.6f}" for v in row))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


_MATRIX_HEADER = re.compile(r"letter-probability matrix:(?P<rest>.*)", re.IGNORECASE)
_WIDTH = re.compile(r"\bw=\s*(\d+)")
_NSITES = re.compile(r"\bnsites=\s*([0-9.eE+-]+)")


def read_meme(path: str | Path) -> list[PWM]:
    """Parse the motifs of a MEME v4/v5 text file (``.gz`` allowed).

    Each :class:`PWM` carries ``meta`` keys ``id``, ``alt`` (the protein name, may be
    empty), ``alphabet`` (``ACGT`` or ``ACGU``), ``file`` and ``url``. Rows are
    renormalised to sum to one. The column order is the alphabet order, A/C/G/(T|U).
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        lines = [line.strip() for line in handle]
    alphabet = "ACGT"
    pwms: list[PWM] = []
    motif_id, alt = None, ""
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.upper().startswith("ALPHABET="):
            letters = line.split("=", 1)[1].strip().upper()
            if letters not in {"ACGT", "ACGU"}:
                raise ValueError(f"{path}: unsupported MEME alphabet {letters!r}")
            alphabet = letters
        elif line.startswith("MOTIF"):
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"{path}: MOTIF line without an identifier: {line!r}")
            motif_id, alt = parts[1], (parts[2] if len(parts) > 2 else "")
        elif (match := _MATRIX_HEADER.match(line)) is not None:
            if motif_id is None:
                raise ValueError(f"{path}: probability matrix before any MOTIF line")
            width_match = _WIDTH.search(match.group("rest"))
            if width_match is None:
                raise ValueError(f"{path}: matrix header without w= for {motif_id}")
            width = int(width_match.group(1))
            nsites_match = _NSITES.search(match.group("rest"))
            rows: list[list[float]] = []
            while len(rows) < width and index < len(lines):
                row = lines[index]
                index += 1
                if not row:
                    continue
                values = [float(v) for v in row.split()]
                if len(values) != 4:
                    raise ValueError(f"{path}: motif {motif_id} row has {len(values)} columns")
                rows.append(values)
            if len(rows) != width:
                raise ValueError(f"{path}: motif {motif_id} has {len(rows)} of {width} rows")
            probs = np.clip(np.asarray(rows, dtype=np.float64), 0.0, None)
            probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
            url = ""
            peek = index
            while peek < len(lines) and not lines[peek]:
                peek += 1
            if peek < len(lines) and lines[peek].startswith("URL"):
                url = lines[peek].split(None, 1)[1] if " " in lines[peek] else ""
            pwms.append(
                PWM(
                    name=motif_id,
                    probs=probs,
                    nsites=int(float(nsites_match.group(1))) if nsites_match else 20,
                    meta={"id": motif_id, "alt": alt, "alphabet": alphabet,
                          "file": path.name, "url": url},
                )
            )
    return pwms


def tomtom_command(meme_path: str | Path, reference_db: str = "JASPAR2022_CORE.meme") -> str:
    """The external TOMTOM command to match exported motifs to a reference database."""
    return f"tomtom -oc tomtom_out -thresh 0.1 {meme_path} {reference_db}"
