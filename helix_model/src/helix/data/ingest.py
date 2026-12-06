"""Generic sequence ingestion: FASTA / FASTQ / CSV / Parquet -> SequenceRecord.

FASTA/FASTQ/CSV are parsed with the standard library (no heavy deps). Parquet is
optional and only imported on demand. All readers return the canonical
:class:`SequenceRecord`, so downstream code is format-agnostic.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from helix.data.schema import SequenceRecord


def _open_text(path: str | Path) -> IO[str]:
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")  # type: ignore[return-value]
    return open(path, encoding="utf-8")


def iter_fasta(path: str | Path, *, modality: str | None = None) -> Iterator[SequenceRecord]:
    """Stream a (optionally gzipped) FASTA file one record at a time."""
    with _open_text(path) as fh:
        header: str | None = None
        chunks: list[str] = []
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith(">"):
                if header is not None:
                    yield _fasta_record(header, "".join(chunks), modality)
                header = line[1:].strip()
                chunks = []
            elif line:
                chunks.append(line)
        if header is not None:
            yield _fasta_record(header, "".join(chunks), modality)


def read_fasta(path: str | Path, *, modality: str | None = None) -> list[SequenceRecord]:
    """Parse a (optionally gzipped) FASTA file."""
    return list(iter_fasta(path, modality=modality))


def _fasta_record(header: str, seq: str, modality: str | None) -> SequenceRecord:
    record_id = header.split()[0] if header else None
    return SequenceRecord(sequence=seq, modality=modality, record_id=record_id)


def read_fastq(path: str | Path, *, modality: str | None = None) -> list[SequenceRecord]:
    """Parse a (optionally gzipped) FASTQ file (quality scores discarded)."""
    records: list[SequenceRecord] = []
    with _open_text(path) as fh:
        for header, seq in _iter_fastq(fh):
            records.append(
                SequenceRecord(
                    sequence=seq,
                    modality=modality,
                    record_id=header.split()[0] if header else None,
                )
            )
    return records


def _iter_fastq(fh: IO[str]) -> Iterator[tuple[str, str]]:
    while True:
        h = fh.readline()
        if not h:
            return
        seq = fh.readline().rstrip("\n")
        fh.readline()  # '+'
        fh.readline()  # quality
        yield h[1:].strip(), seq


def _optional_text(row: dict[str, str | None], key: str) -> str | None:
    value = row.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(row: dict[str, str | None], key: str) -> int | None:
    text = _optional_text(row, key)
    if text is None:
        return None
    return int(text)


def _parse_int_list(text: str | None) -> list[int] | None:
    if text is None or not str(text).strip():
        return None
    parts = [part.strip() for part in str(text).replace(";", ",").split(",")]
    return [int(part) for part in parts if part]


def _parse_float_list(text: str) -> list[float]:
    parts = [part.strip() for part in text.replace(";", ",").split(",")]
    return [float(part) for part in parts if part]


def read_csv(
    path: str | Path,
    *,
    sequence_column: str = "sequence",
    label_column: str | None = None,
    modality_column: str | None = None,
    species_column: str | None = None,
    delimiter: str = ",",
    modality: str | None = None,
) -> list[SequenceRecord]:
    """Parse a CSV/TSV of sequences plus optional metadata columns.

    Recognized optional columns are ``species``, ``strand``, ``ortholog_group``,
    ``chrom``, ``start``, ``end``, ``structure``, ``motif_labels``, ``source_split``,
    and ``dot_bracket``. Columns named ``aux_<name>`` become aligned numeric tracks.
    Any other non-empty column is kept in ``meta``.
    """
    reserved = {
        sequence_column,
        label_column,
        modality_column,
        species_column,
        "id",
        "sequence",
        "seq",
        "text",
        "label",
        "labels",
        "class",
        "species",
        "strand",
        "ortholog_group",
        "chrom",
        "chromosome",
        "start",
        "end",
        "structure",
        "motif_labels",
        "source_split",
        "dot_bracket",
    }
    records: list[SequenceRecord] = []
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for i, row in enumerate(reader):
            seq = (row.get(sequence_column) or "").strip()
            if not seq:
                continue
            species = row.get(species_column) if species_column else _optional_text(row, "species")
            aux_keys = [key for key in row if key and key.startswith("aux_") and row.get(key)]
            aux_tracks = (
                {key[4:]: _parse_float_list(str(row[key])) for key in aux_keys} if aux_keys else None
            )
            meta = {
                key: value
                for key, value in row.items()
                if key
                and key not in reserved
                and not key.startswith("aux_")
                and value not in (None, "")
            }
            source_split = _optional_text(row, "source_split")
            if source_split is not None:
                meta["source_split"] = source_split
            dot_bracket = _optional_text(row, "dot_bracket")
            if dot_bracket is not None:
                meta["dot_bracket"] = dot_bracket
            record_id = _optional_text(row, "id") or f"row{i}"
            records.append(
                SequenceRecord(
                    sequence=seq,
                    modality=(row.get(modality_column) if modality_column else None) or modality,
                    strand=_optional_text(row, "strand"),
                    species=species.strip() if isinstance(species, str) and species.strip() else None,
                    function_label=row.get(label_column) if label_column else None,
                    ortholog_group=_optional_text(row, "ortholog_group"),
                    chrom=_optional_text(row, "chrom") or _optional_text(row, "chromosome"),
                    start=_optional_int(row, "start"),
                    end=_optional_int(row, "end"),
                    aux_tracks=aux_tracks,
                    structure=_parse_int_list(_optional_text(row, "structure")),
                    motif_labels=_parse_int_list(_optional_text(row, "motif_labels")),
                    record_id=record_id,
                    meta=meta,
                )
            )
    return records


def read_parquet(
    path: str | Path,
    *,
    sequence_column: str = "sequence",
    label_column: str | None = None,
    modality: str | None = None,
) -> list[SequenceRecord]:
    """Parse a Parquet file. Requires ``pandas``/``pyarrow`` (optional dependency)."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError(
            "read_parquet requires pandas + pyarrow. Install with "
            "`pip install pandas pyarrow`."
        ) from exc
    df = pd.read_parquet(path)
    records: list[SequenceRecord] = []
    for i, row in df.iterrows():
        seq = str(row[sequence_column])
        records.append(
            SequenceRecord(
                sequence=seq,
                modality=modality,
                function_label=(str(row[label_column]) if label_column else None),
                record_id=str(row.get("id", f"row{i}")),
            )
        )
    return records


def load_any(path: str | Path, **kwargs: Any) -> list[SequenceRecord]:
    """Dispatch on file extension to the appropriate reader."""
    p = Path(path)
    suffixes = [s.lower() for s in p.suffixes]
    stem = suffixes[-2] if suffixes and suffixes[-1] == ".gz" and len(suffixes) > 1 else (
        suffixes[-1] if suffixes else ""
    )
    if stem in {".fasta", ".fa", ".fna"}:
        return read_fasta(p, modality=kwargs.get("modality"))
    if stem in {".fastq", ".fq"}:
        return read_fastq(p, modality=kwargs.get("modality"))
    if stem in {".csv", ".tsv"}:
        return read_csv(p, delimiter="\t" if stem == ".tsv" else ",", **kwargs)
    if stem == ".parquet":
        return read_parquet(p, **kwargs)
    raise ValueError(f"Unsupported file type: {p}")
