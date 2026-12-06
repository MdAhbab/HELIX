"""The canonical HELIX record schema.

Every sample — synthetic, pre-training, or a downstream benchmark example — is
represented by a single :class:`SequenceRecord`. Keeping one schema means the
encoder, augmentations, masking, splitting, and every loss read the same fields and
degrade gracefully when optional metadata (function label, ortholog group, aligned
tracks) is absent.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SequenceRecord:
    """One DNA or RNA sequence with its (optional) biological metadata.

    Attributes
    ----------
    sequence:
        Raw nucleotide string (A/C/G/T/U/N, case-insensitive).
    modality:
        ``"DNA"`` or ``"RNA"`` (or ``None`` -> unknown).
    strand:
        ``"+"``, ``"-"`` or ``None``.
    species:
        Free-form species/assembly identifier; also a candidate split-group key.
    condition:
        Experimental condition/assay identifier (used as a domain label).
    function_label:
        Optional function class (drives supervised contrast). ``None`` disables the
        SupCon term for this example.
    ortholog_group:
        Optional homology-cluster id; sequences sharing it are cross-species positives.
    chrom / start / end:
        Optional genomic coordinates (leakage-safe splitting by chromosome).
    aux_tracks:
        Optional aligned per-base numeric tracks (name -> list[float] of length ==
        len(sequence)), e.g. conservation, chromatin accessibility, probing reactivity.
    structure:
        Optional per-base secondary-structure label / pairing partner index for RNA.
    motif_labels:
        Optional multi-hot list marking which motifs are present (motif-presence head).
    record_id:
        Stable identifier for provenance and prediction bookkeeping.
    """

    sequence: str
    modality: str | None = None
    strand: str | None = None
    species: str | None = None
    condition: str | None = None
    function_label: str | int | None = None
    ortholog_group: str | None = None
    chrom: str | None = None
    start: int | None = None
    end: int | None = None
    aux_tracks: dict[str, list[float]] | None = None
    structure: list[int] | None = None
    motif_labels: list[int] | None = None
    record_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sequence)

    def group_key(self, key: str | None) -> str:
        """Return the value used for leakage-safe grouped splitting.

        ``key`` is one of ``"chromosome"``, ``"species"``, ``"homology"`` or ``None``.
        Missing values fall back to the record id so an example is never silently
        merged into an unrelated group.
        """
        if key is None:
            return self.record_id or repr(id(self))
        if key == "chromosome":
            return self.chrom or (self.record_id or "unknown")
        if key == "species":
            return self.species or "unknown"
        if key == "homology":
            return self.ortholog_group or (self.record_id or "unknown")
        raise ValueError(f"Unknown split_group_key: {key!r}")

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> SequenceRecord:
        return cls(**json.loads(line))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SequenceRecord:
        known = set(cls.__dataclass_fields__)
        extra = {k: v for k, v in d.items() if k not in known}
        base = {k: v for k, v in d.items() if k in known}
        rec = cls(**base)
        if extra:
            rec.meta.update(extra)
        return rec


def write_jsonl(records: list[SequenceRecord], path: str) -> None:
    """Serialise records to a JSONL file (one record per line).

    Lines end in ``\\n`` on every OS, so the payload SHA-256 is platform-independent.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")


def read_jsonl(path: str) -> list[SequenceRecord]:
    """Load records from a JSONL file written by :func:`write_jsonl`."""
    out: list[SequenceRecord] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(SequenceRecord.from_json(line))
    return out
