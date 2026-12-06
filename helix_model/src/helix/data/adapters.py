"""Reproducible download/preparation adapters for public benchmarks.

Adapters for GUE (DNABERT-2), the Genomic Benchmarks suite, Rfam RNA families, BEACON,
and the 18 revised Nucleotide Transformer downstream tasks.
Each adapter (1) fetches the raw payload into ``data/raw`` when ``download=True``,
(2) parses it into canonical :class:`SequenceRecord`s via :mod:`helix.data.ingest`,
(3) writes a processed JSONL under ``data/processed`` and a provenance
:class:`Manifest` under ``data/manifests``.

These require network access and are intentionally *not* invoked by the test suite
or the smoke workflow (the CPU verification path uses the synthetic generator). They
are here so a real preparation run on the GPU box is one command and fully logged.
The parsing paths are unit-tested against tiny local fixtures.
"""

from __future__ import annotations

import csv
import gzip
import os
import random
import re
import urllib.request
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from helix.data.ingest import iter_fasta, read_csv, read_fasta
from helix.data.kmers import minimizers
from helix.data.manifest import Manifest, sha256_file, sha256_text
from helix.data.schema import SequenceRecord, write_jsonl

# Documented sources (URLs may need updating; kept explicit for provenance).
GUE_INFO = {
    "source_url": "https://huggingface.co/datasets/leannmlindsey/GUE",
    "license": "see DNABERT-2 repository (Apache-2.0 code; datasets per original sources)",
    "citation": "Zhou et al., DNABERT-2 (2023); GUE benchmark",
}
GENOMIC_BENCHMARKS_INFO = {
    "source_url": "https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks",
    "license": "Apache-2.0",
    "citation": "Gresova et al., Genomic Benchmarks (2023)",
}
# A fixed release, not CURRENT, so a re-run fetches the same sequences. 15.1 is the
# release CURRENT pointed to when this was pinned (identical files, byte for byte).
RFAM_RELEASE = "15.1"
RFAM_FASTA_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/Rfam/{release}/fasta_files/{family}.fa.gz"
)
RFAM_INFO = {
    "source_url": "https://rfam.org",
    "license": "CC0",
    "citation": f"Rfam release {RFAM_RELEASE} (Kalvari et al., Rfam 14, 2021, for the method)",
}
BEACON_INFO = {
    "source_url": "https://huggingface.co/collections/jiahaozhang2003/beacon",
    "license": "upstream BEACON task sources; see Ren et al., NeurIPS 2024",
    "citation": "Ren et al., BEACON (NeurIPS 2024 Datasets and Benchmarks)",
}
# Sequence-level tasks the current heads can score. Contact and distance maps
# need an LxL decoder this package does not implement.
BEACON_TASKS = {
    "noncoding_rna_family": "jiahaozhang2003/beacon-noncoding-rna-family",
    "secondary_structure": "jiahaozhang2003/beacon-secondary-structure",
}
GENOMIC_BENCHMARKS_MIRROR = "katarinagresova/Genomic_Benchmarks_{task}"
# The revised Nucleotide Transformer downstream tasks: 18 task directories, each with an
# official train and test parquet file (no validation split) of human DNA. The card
# declares no license (its YAML metadata is empty at the pinned commit), so the field
# says so instead of guessing; the inputs are ENCODE, SCREEN, EPDnew and GENCODE.
NT_REPOSITORY = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"
NT_INFO = {
    "source_url": f"https://huggingface.co/datasets/{NT_REPOSITORY}",
    "license": (
        "not declared on the dataset card (empty metadata at the pinned revision); "
        "built from ENCODE, SCREEN, EPDnew and GENCODE V44 data, see the card"
    ),
    "citation": (
        "Dalla-Torre et al., Nucleotide Transformer, Nature Methods 22 (2025); "
        "revised downstream tasks"
    ),
}
NT_TASKS = (
    "promoter_all",
    "promoter_tata",
    "promoter_no_tata",
    "enhancers",
    "enhancers_types",
    "splice_sites_all",
    "splice_sites_acceptors",
    "splice_sites_donors",
    "H2AFZ",
    "H3K27ac",
    "H3K27me3",
    "H3K36me3",
    "H3K4me1",
    "H3K4me2",
    "H3K4me3",
    "H3K9ac",
    "H3K9me3",
    "H4K20me1",
)
NT_SPLITS = ("train", "test")
NT_FILE_URL = "https://huggingface.co/datasets/{repository}/resolve/{revision}/{task}/{split}.parquet"
# Hugging Face dataset commits the evaluation sets were prepared from (the commit SHA
# a ``revision=`` pins). Repositories not listed load their default branch, and the
# resolved commit is looked up and recorded when the Hub is reachable.
PINNED_REVISIONS = {
    NT_REPOSITORY: "851f9946252e90c665cdb3cc3eedb78f1f26197c",
    "leannmlindsey/GUE": "240df51a2cd2c0fb1d88efffaf86e8d1e477f932",
    "jiahaozhang2003/beacon-noncoding-rna-family": "9e00903b4b3d26e249825346e8ca2e0c59d6cc4a",
    "jiahaozhang2003/beacon-secondary-structure": "3a50bdf8fcfbb3149974da2a9279dccd4d7a26fd",
    "katielink/genomic-benchmarks": "37c8b9e9da6c7690180e47fcb87ba741001d1338",
    "katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs": (
        "85458172cab6cffad46cb172e64ca94780506ed6"
    ),
    "katarinagresova/Genomic_Benchmarks_demo_human_or_worm": (
        "a4f7f76b18a38f43ff3a7d5e8299408c3c121df2"
    ),
    "katarinagresova/Genomic_Benchmarks_dummy_mouse_enhancers_ensembl": (
        "d4d48371e76b0c46717592c32c183c04b19ad16b"
    ),
    "katarinagresova/Genomic_Benchmarks_human_enhancers_cohn": (
        "49ef8d0d80087ece7441096afcef0123b0781ce0"
    ),
    "katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl": (
        "1e4a3993d89263e6496b64824cad9716c5f6643b"
    ),
    "katarinagresova/Genomic_Benchmarks_human_ensembl_regulatory": (
        "8c014854d2aa093c37e2f161a241a35ece583fac"
    ),
    "katarinagresova/Genomic_Benchmarks_human_nontata_promoters": (
        "e0003669df0a180c8570ebe091ed91f20fa080ec"
    ),
    "katarinagresova/Genomic_Benchmarks_human_ocr_ensembl": (
        "3c07e4be6425be11073baa2daacf6c143c64e4ff"
    ),
}
NT_REVISION = PINNED_REVISIONS[NT_REPOSITORY]
# ``<chrom>:<start>-<end>|<label>`` is how the NT tables name a row.
_NT_NAME = re.compile(r"^(?P<chrom>[^:|\s]+):(?P<start>\d+)-(?P<end>\d+)(?:\|.*)?$")
_DOT_OPEN = set("([{<ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_DOT_CLOSE = set(")]}>abcdefghijklmnopqrstuvwxyz")

_USER_AGENT = "helix-data-adapter/0.1"
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "dev": "validation",
    "valid": "validation",
    "validation": "validation",
    "val": "validation",
    "test": "test",
}


_DOWNLOAD_TIMEOUT = 60.0  # seconds without data before a read fails
_DOWNLOAD_CHUNK = 1 << 20


def _cached_download_ok(path: Path) -> bool:
    """True for a non-empty cached file; a ``.gz`` must also decompress to its end."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as handle:
                while handle.read(_DOWNLOAD_CHUNK):
                    pass
    except (OSError, EOFError, zlib.error):
        return False
    return True


def _http_download(
    url: str,
    dest: str | Path,
    *,
    overwrite: bool = False,
    timeout: float = _DOWNLOAD_TIMEOUT,
) -> Path:
    """Download ``url`` to ``dest`` through a temporary file and an atomic rename.

    A cached ``dest`` is reused only when it is complete (non-empty, and a valid gzip
    stream for ``.gz``); a 0-byte or truncated file is fetched again. The body is
    streamed in chunks with a socket ``timeout``, and a short read against
    ``Content-Length`` fails instead of leaving a partial file behind.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and _cached_download_ok(dest):
        return dest
    partial = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(partial, "wb") as fh:  # noqa: S310
            expected = resp.headers.get("Content-Length")
            received = 0
            while True:
                block = resp.read(_DOWNLOAD_CHUNK)
                if not block:
                    break
                fh.write(block)
                received += len(block)
        if expected is not None and received != int(expected):
            raise OSError(f"Short download of {url}: got {received} of {expected} bytes")
        os.replace(partial, dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return dest


def _filename_stem(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return Path(name).stem


def _infer_split(path: Path, explicit: str | None = None) -> str:
    stem = _filename_stem(path)
    candidates = [explicit, stem, path.parent.name, path.name]
    for candidate in candidates:
        if candidate is None:
            continue
        normalized = _SPLIT_ALIASES.get(str(candidate).lower())
        if normalized is not None:
            return normalized
    for alias, normalized in _SPLIT_ALIASES.items():
        if stem.endswith("_" + alias) or stem.endswith("-" + alias):
            return normalized
    return "unspecified"


def _is_table(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return name.endswith(".csv") or name.endswith(".tsv")


def _table_delimiter(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return "\t" if name.endswith(".tsv") else ","


def dot_bracket_to_labels(annotation: str) -> list[int]:
    """Map dot-bracket notation onto the 3-class structure head.

    Unpaired bases are 0, opening brackets are 1, and closing brackets are 2.
    """
    labels: list[int] = []
    for char in annotation:
        if char.isspace():
            continue
        if char in ".,":
            labels.append(0)
        elif char in _DOT_OPEN:
            labels.append(1)
        elif char in _DOT_CLOSE:
            labels.append(2)
        else:
            raise ValueError(f"Unsupported structure symbol {char!r}")
    return labels


def _apply_dot_bracket(records: list[SequenceRecord]) -> None:
    present = [record.meta.get("dot_bracket") for record in records]
    if not any(present):
        return
    if not all(present):
        raise ValueError("dot_bracket is present for some records and missing for others")
    for record, annotation in zip(records, present, strict=True):
        labels = dot_bracket_to_labels(str(annotation))
        if len(labels) != len(record.sequence):
            raise ValueError(
                f"dot_bracket length {len(labels)} does not match sequence "
                f"length {len(record.sequence)} for {record.record_id}"
            )
        record.structure = labels


def _read_partitioned_csv(
    path: str | Path,
    *,
    modality: str,
    source_split: str | None = None,
) -> tuple[list[SequenceRecord], list[Path]]:
    source = Path(path)
    if source.is_dir():
        files = sorted(
            candidate
            for candidate in source.iterdir()
            if candidate.is_file()
            and _is_table(candidate)
            and _infer_split(candidate) != "unspecified"
        )
        if not files:
            raise FileNotFoundError(
                f"No train/validation/dev/test CSV or TSV files found in {source}"
            )
    elif source.is_file():
        files = [source]
    else:
        raise FileNotFoundError(f"Adapter input not found: {source}")

    records: list[SequenceRecord] = []
    for split_file in files:
        split = _infer_split(split_file, source_split if len(files) == 1 else None)
        parsed = read_csv(
            split_file,
            sequence_column="sequence",
            label_column="label",
            delimiter=_table_delimiter(split_file),
            modality=modality,
        )
        for record in parsed:
            record.meta.update(
                {
                    "source_split": split,
                    "source_file": str(split_file),
                }
            )
        records.extend(parsed)
    return records, files


def _hub_head_revision(repository: str) -> str | None:
    """Current commit SHA of a dataset repository, or ``None`` when the Hub is unreachable."""
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repository).sha
    except Exception:  # offline, rate limited, or not installed: recorded as unpinned
        return None


def _prepare_huggingface_dataset(
    repository: str,
    config_name: str | None,
    *,
    dataset_name: str,
    out_dir: str | Path,
    modality: str,
    info: dict,
    task_name: str | None = None,
    revision: str | None = None,
) -> Manifest:
    """Download a named Hugging Face dataset while preserving official splits.

    ``revision`` is a commit SHA (default: :data:`PINNED_REVISIONS`); the commit used is
    recorded in the manifest as ``extra.source_revision``.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional network dependency
        raise RuntimeError(
            "Hugging Face preparation requires `pip install -e '.[data]'`."
        ) from exc

    revision = revision or PINNED_REVISIONS.get(repository) or _hub_head_revision(repository)
    loaded = (
        load_dataset(repository, revision=revision)
        if config_name is None
        else load_dataset(repository, name=config_name, revision=revision)
    )
    task = task_name or config_name or repository.rsplit("/", 1)[-1]
    records: list[SequenceRecord] = []
    fingerprints: dict[str, str | None] = {}
    upstream_license: str | None = None
    version: str | None = None
    for split_name, split in loaded.items():
        fingerprints[str(split_name)] = getattr(split, "_fingerprint", None)
        split_info = getattr(split, "info", None)
        if split_info is not None:
            upstream_license = upstream_license or getattr(split_info, "license", None)
            raw_version = getattr(split_info, "version", None)
            version = version or (str(raw_version) if raw_version is not None else None)
        for index, row in enumerate(split):
            sequence = next(
                (
                    row[key]
                    for key in ("sequence", "seq", "text")
                    if key in row and row[key] is not None
                ),
                None,
            )
            if sequence is None:
                raise ValueError(
                    f"{repository}/{task} split {split_name} has no sequence column. "
                    "Coordinate-only tables are not expanded into sequences here."
                )
            label = next(
                (row[key] for key in ("label", "labels", "class") if key in row),
                None,
            )
            dot_bracket = row.get("dot_bracket")
            meta = {
                "source_split": str(split_name),
                "source_repository": repository,
                "source_config": config_name or task,
            }
            if dot_bracket:
                meta["dot_bracket"] = str(dot_bracket)
            start = row.get("start")
            end = row.get("end")
            records.append(
                SequenceRecord(
                    sequence=str(sequence),
                    modality=modality,
                    strand=str(row["strand"]) if row.get("strand") else None,
                    species=str(row["species"]) if row.get("species") else None,
                    function_label=label,
                    chrom=str(row["chrom"]) if row.get("chrom") else (
                        str(row["region"]) if row.get("region") else None
                    ),
                    start=int(start) if start is not None and start != "" else None,
                    end=int(end) if end is not None and end != "" else None,
                    record_id=str(row["id"]) if row.get("id") not in (None, "") else (
                        f"{dataset_name}:{task}:{split_name}:{index}"
                    ),
                    meta=meta,
                )
            )
    _apply_dot_bracket(records)
    return _finalize(
        dataset_name,
        task,
        records,
        Path(out_dir),
        info,
        source_files=[],
        version=version,
        extra={
            "source_reference": f"hf://{repository}/{task}",
            "source_repository": repository,
            "source_revision": revision,
            "source_fingerprints": fingerprints,
            "upstream_license": upstream_license,
        },
    )


def download_gue(
    task: str,
    *,
    out_dir: str | Path = "data",
    revision: str | None = None,
) -> Manifest:
    """Download and normalize one official GUE configuration from Hugging Face."""
    return _prepare_huggingface_dataset(
        "leannmlindsey/GUE",
        task,
        dataset_name="gue",
        out_dir=out_dir,
        modality="DNA",
        info=GUE_INFO,
        revision=revision,
    )


def download_genomic_benchmark(
    dataset_name: str,
    *,
    out_dir: str | Path = "data",
    repository: str | None = None,
    revision: str | None = None,
) -> Manifest:
    """Download and normalize one Genomic Benchmarks task.

    By default the sequence mirror ``katarinagresova/Genomic_Benchmarks_<task>`` is
    used. (``katielink/genomic-benchmarks`` now holds coordinate-only tables, which
    carry no sequences.) Each mirror has one configuration with ``train`` and ``test``
    splits and ``seq``/``label`` columns.
    """
    return _prepare_huggingface_dataset(
        repository or GENOMIC_BENCHMARKS_MIRROR.format(task=dataset_name),
        None,
        dataset_name="genomic_benchmarks",
        out_dir=out_dir,
        modality="DNA",
        info=GENOMIC_BENCHMARKS_INFO,
        task_name=dataset_name,
        revision=revision,
    )


def _source_extra(repository: str | None, revision: str | None) -> dict[str, Any]:
    """Provenance of a local copy of a Hugging Face dataset (``--input`` preparation)."""
    if repository is None and revision is None:
        return {}
    revision = revision or (PINNED_REVISIONS.get(repository) if repository else None)
    return {"source_repository": repository, "source_revision": revision}


def prepare_gue(
    task: str,
    csv_path: str | Path,
    *,
    out_dir: str | Path = "data",
    modality: str = "DNA",
    source_split: str | None = None,
    source_repository: str | None = None,
    source_revision: str | None = None,
) -> Manifest:
    """Prepare one GUE task from a split directory or one local CSV.

    A directory is scanned for ``train``, ``dev``/``validation``, and ``test`` CSVs.
    For one file, pass ``source_split`` when its filename does not identify the split.
    """
    records, source_files = _read_partitioned_csv(
        csv_path, modality=modality, source_split=source_split
    )
    return _finalize(
        "gue",
        task,
        records,
        Path(out_dir),
        GUE_INFO,
        source_files=source_files,
        extra=_source_extra(source_repository, source_revision),
    )


def _has_class_folders(root: Path) -> bool:
    if not root.is_dir():
        return False
    for child in root.iterdir():
        if (
            child.is_dir()
            and _infer_split(child) != "unspecified"
            and any(path.is_dir() for path in child.iterdir())
        ):
            return True
    return False


def _sequences_in_file(path: Path, modality: str) -> list[tuple[str, str | None]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith(">"):
        return [
            (record.sequence, record.record_id)
            for record in read_fasta(path, modality=modality)
        ]
    return [("".join(text.split()), path.stem)]


def _read_class_folders(
    root: Path, *, modality: str
) -> tuple[list[SequenceRecord], list[Path]]:
    """Read the official Genomic Benchmarks ``split/class/sequence`` layout."""
    split_dirs = sorted(
        path for path in root.iterdir() if path.is_dir() and _infer_split(path) != "unspecified"
    )
    if not split_dirs:
        raise FileNotFoundError(f"No train/validation/dev/test class folders found in {root}")
    records: list[SequenceRecord] = []
    files: list[Path] = []
    for split_dir in split_dirs:
        split = _infer_split(split_dir)
        class_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
        if not class_dirs:
            raise FileNotFoundError(f"No class folders in {split_dir}")
        for class_dir in class_dirs:
            seq_files = sorted(
                path
                for path in class_dir.rglob("*")
                if path.is_file() and not path.name.startswith(".")
            )
            if not seq_files:
                raise FileNotFoundError(f"No sequence files in {class_dir}")
            for seq_file in seq_files:
                found = _sequences_in_file(seq_file, modality)
                if not found:
                    raise ValueError(f"No sequence text in {seq_file}")
                for sequence, record_id in found:
                    records.append(
                        SequenceRecord(
                            sequence=sequence,
                            modality=modality,
                            function_label=class_dir.name,
                            record_id=record_id or seq_file.stem,
                            meta={
                                "source_split": split,
                                "source_file": str(seq_file),
                                "class_name": class_dir.name,
                            },
                        )
                    )
                files.append(seq_file)
    return records, files


def prepare_genomic_benchmark(
    dataset_name: str,
    csv_path: str | Path,
    *,
    out_dir: str | Path = "data",
    modality: str = "DNA",
    source_split: str | None = None,
    source_repository: str | None = None,
    source_revision: str | None = None,
) -> Manifest:
    """Prepare one Genomic Benchmarks dataset from split CSVs or class folders.

    Class folders follow the official package layout ``train/<class>/<id>.txt``
    and ``test/<class>/<id>.txt``. CSV directories use the same split names.
    ``source_repository``/``source_revision`` record which Hugging Face mirror commit
    a local copy came from.
    """
    source = Path(csv_path)
    if _has_class_folders(source):
        records, source_files = _read_class_folders(source, modality=modality)
    else:
        records, source_files = _read_partitioned_csv(
            csv_path, modality=modality, source_split=source_split
        )
    return _finalize(
        "genomic_benchmarks", dataset_name, records, Path(out_dir),
        GENOMIC_BENCHMARKS_INFO, source_files=source_files,
        extra=_source_extra(source_repository, source_revision),
    )


# Rfam has no official partition. Members of one family are grouped into homology
# clusters (single linkage: two sequences join when they share an exact substring of
# at least K + W - 1 = 28 nt, detected through shared (K, W) minimizers; identical
# sequences always join). Whole clusters go to train/validation/test within each
# family, so every family is classifiable in every split while near-identical copies
# never straddle a boundary.
RFAM_SPLIT_PROTOCOL = "rfam_family_homology_clusters_v1"
RFAM_CLUSTER_K = 21
RFAM_CLUSTER_W = 8
RFAM_SPLIT_SEED = 0
RFAM_VAL_FRACTION = 0.1
RFAM_TEST_FRACTION = 0.1
# Per-family cap. Some families are huge (RF00005 tRNA has 5.3 M sequences), so a family
# above the cap is reduced before clustering: a seeded uniform pool of at most
# RFAM_POOL_FACTOR * cap records is drawn in one streaming pass, the pool is clustered,
# and whole clusters are then sampled (seeded) until the cap is filled.
RFAM_MAX_PER_FAMILY = 2000
RFAM_POOL_FACTOR = 25
RFAM_CAPPED_PROTOCOL = "rfam_family_homology_clusters_v2_capped"


def _family_seed(family: str) -> list[int]:
    return [RFAM_SPLIT_SEED, zlib.crc32(family.encode("ascii", errors="replace"))]


def _read_rfam_family(
    raw: Path, family: str, max_per_family: int | None
) -> tuple[list[SequenceRecord], int]:
    """Read a family; with a cap, keep a seeded uniform pool (reservoir sampling).

    Returns the records (in file order) and the number of sequences in the file.
    """
    if max_per_family is None:
        records = read_fasta(raw, modality="RNA")
        return records, len(records)
    limit = RFAM_POOL_FACTOR * max_per_family
    rng = random.Random(f"{RFAM_SPLIT_SEED}:{family}")
    pool: list[tuple[int, SequenceRecord]] = []
    seen = 0
    for record in iter_fasta(raw, modality="RNA"):
        if seen < limit:
            pool.append((seen, record))
        else:
            slot = rng.randrange(seen + 1)
            if slot < limit:
                pool[slot] = (seen, record)
        seen += 1
    pool.sort(key=lambda item: item[0])
    return [record for _, record in pool], seen


def _sample_clusters(sizes: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean keep-mask over clusters: whole clusters in random order up to ``cap`` records.

    A cluster that would overshoot the cap is skipped and later, smaller ones are still
    tried, so a cluster larger than the cap is never kept.
    """
    keep = np.zeros(sizes.size, dtype=bool)
    total = 0
    for cluster in rng.permutation(sizes.size):
        size = int(sizes[cluster])
        if total + size <= cap:
            keep[cluster] = True
            total += size
            if total == cap:
                break
    return keep


def _homology_clusters(records: list[SequenceRecord]) -> np.ndarray:
    """Cluster label per record from shared minimizers and identical sequences."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(records)
    hashes: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    for index, record in enumerate(records):
        found = minimizers(record.sequence, RFAM_CLUSTER_K, RFAM_CLUSTER_W)
        hashes.append(found)
        owners.append(np.full(found.size, index, dtype=np.int64))
    identical: dict[str, int] = {}
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    for index, record in enumerate(records):
        key = record.sequence.upper().replace("T", "U")
        first = identical.setdefault(key, index)
        if first != index:
            left.append(np.array([first]))
            right.append(np.array([index]))
    all_hashes = np.concatenate(hashes) if hashes else np.empty(0, dtype=np.uint64)
    all_owners = np.concatenate(owners) if owners else np.empty(0, dtype=np.int64)
    order = np.argsort(all_hashes, kind="stable")
    sorted_hashes, sorted_owners = all_hashes[order], all_owners[order]
    same = sorted_hashes[1:] == sorted_hashes[:-1]
    left.append(sorted_owners[:-1][same])
    right.append(sorted_owners[1:][same])
    rows = np.concatenate(left) if left else np.empty(0, dtype=np.int64)
    cols = np.concatenate(right) if right else np.empty(0, dtype=np.int64)
    graph = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels


def _assign_rfam_splits(
    records: list[SequenceRecord],
    *,
    max_per_family: int | None = None,
    family_totals: dict[str, int] | None = None,
) -> tuple[list[SequenceRecord], dict[str, Any]]:
    """Write a fixed homology-cluster partition into ``meta["source_split"]``.

    With ``max_per_family`` a family with more records is first reduced to whole
    clusters (seeded) totalling at most that many records. Returns the kept records
    and the protocol summary, which reports each family's largest cluster as a
    fraction of the family. Fails closed when a family has fewer than three clusters,
    because it could not appear in train, validation, and test without splitting a
    cluster.
    """
    by_family: dict[str, list[SequenceRecord]] = {}
    for record in records:
        by_family.setdefault(str(record.function_label), []).append(record)
    rng = np.random.default_rng(RFAM_SPLIT_SEED)
    summary: dict[str, Any] = {}
    kept: list[SequenceRecord] = []
    capped = False
    for family in sorted(by_family):
        members = by_family[family]
        n_pool = len(members)
        labels = _homology_clusters(members)
        pool_ids, inverse, pool_sizes = np.unique(labels, return_inverse=True, return_counts=True)
        row: dict[str, Any] = {
            "n_in_file": (family_totals or {}).get(family, n_pool),
            "n_pool": n_pool,
            "n_clusters_pool": int(pool_ids.size),
            "largest_cluster_fraction_pool": round(float(np.max(pool_sizes)) / n_pool, 4),
        }
        if max_per_family is not None and n_pool > max_per_family:
            capped = True
            keep_cluster = _sample_clusters(
                pool_sizes, max_per_family, np.random.default_rng(_family_seed(family))
            )
            keep = keep_cluster[inverse.reshape(-1)]
            members = [record for record, flag in zip(members, keep, strict=True) if flag]
            labels = labels[keep]
        clusters, cluster_sizes = np.unique(labels, return_counts=True)
        if clusters.size < 3:
            raise ValueError(
                f"Rfam family {family} has {clusters.size} homology cluster(s); at least "
                "3 are needed to place it in train, validation, and test"
            )
        row["n_records"] = len(members)
        row["largest_cluster_fraction"] = round(float(np.max(cluster_sizes)) / len(members), 4)
        order = clusters[rng.permutation(clusters.size)]
        n_test = max(1, int(round(RFAM_TEST_FRACTION * clusters.size)))
        n_val = max(1, int(round(RFAM_VAL_FRACTION * clusters.size)))
        split_of = {int(c): "test" for c in order[:n_test]}
        split_of.update({int(c): "validation" for c in order[n_test : n_test + n_val]})
        counts: Counter[str] = Counter()
        for record, label in zip(members, labels, strict=True):
            split = split_of.get(int(label), "train")
            record.meta["source_split"] = split
            record.meta["rfam_cluster"] = f"{family}:{int(label)}"
            counts[split] += 1
        summary[family] = {"n_clusters": int(clusters.size), **row, **dict(sorted(counts.items()))}
        kept.extend(members)
    protocol: dict[str, Any] = {
        "protocol": RFAM_CAPPED_PROTOCOL if capped else RFAM_SPLIT_PROTOCOL,
        "group_key": "within-family homology cluster (meta.rfam_cluster)",
        "minimizer_k": RFAM_CLUSTER_K,
        "minimizer_w": RFAM_CLUSTER_W,
        "min_shared_exact_substring": RFAM_CLUSTER_K + RFAM_CLUSTER_W - 1,
        "seed": RFAM_SPLIT_SEED,
        "val_fraction": RFAM_VAL_FRACTION,
        "test_fraction": RFAM_TEST_FRACTION,
        "max_per_family": max_per_family,
        "families": summary,
    }
    if max_per_family is not None:
        protocol["family_pool_limit"] = RFAM_POOL_FACTOR * max_per_family
        protocol["cap_sampling"] = (
            "a family above its pool limit is reduced to a seeded uniform reservoir sample "
            "(n_pool of n_in_file); the pool is clustered; whole clusters are drawn in "
            "seeded random order while they fit under max_per_family (a cluster that "
            "would overshoot is skipped); the cluster split then runs on the kept records. "
            "largest_cluster_fraction_pool is measured before the cap, "
            "largest_cluster_fraction after it."
        )
    return kept, protocol


def _rfam_extra(split_protocol: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {
        "rfam_release": RFAM_RELEASE,
        "source_reference": RFAM_FASTA_URL.format(release=RFAM_RELEASE, family="<family>"),
        "split_protocol": split_protocol,
        **more,
    }


def prepare_rfam_family(
    family: str,
    *,
    out_dir: str | Path = "data",
    download: bool = False,
    source_path: str | Path | None = None,
    max_per_family: int | None = RFAM_MAX_PER_FAMILY,
) -> Manifest:
    """Prepare one Rfam family (e.g. ``RF00001``) as RNA records.

    With ``download=True`` fetches ``{family}.fa.gz`` from the pinned Rfam release
    (:data:`RFAM_RELEASE`) into ``data/raw``. Otherwise expects the file to already be
    there. ``max_per_family`` caps the family by whole homology clusters (``None`` = no
    cap).
    """
    out_dir = Path(out_dir)
    raw = Path(source_path) if source_path is not None else out_dir / "raw" / f"{family}.fa.gz"
    if download:
        _http_download(RFAM_FASTA_URL.format(release=RFAM_RELEASE, family=family), raw)
    if not raw.is_file() or raw.stat().st_size == 0:
        raise FileNotFoundError(
            f"{raw} not found or empty. Run with download=True or place the Rfam FASTA there."
        )
    records, n_in_file = _read_rfam_family(raw, family, max_per_family)
    for r in records:
        r.condition = family
        r.function_label = family
        r.meta.update({"source_file": str(raw), "rfam_family": family})
    records, split_protocol = _assign_rfam_splits(
        records, max_per_family=max_per_family, family_totals={family: n_in_file}
    )
    return _finalize(
        "rfam", family, records, out_dir, RFAM_INFO, source_files=[raw],
        version=RFAM_RELEASE,
        extra=_rfam_extra(split_protocol),
    )


def prepare_rfam_families(
    families: list[str],
    *,
    out_dir: str | Path = "data",
    download: bool = False,
    source_paths: dict[str, str | Path] | None = None,
    max_per_family: int | None = RFAM_MAX_PER_FAMILY,
) -> Manifest:
    """Prepare several Rfam families as one RNA family-classification corpus.

    Each record's function label is its Rfam accession. Rfam itself has no
    official train/validation/test partition, so a fixed within-family
    homology-cluster partition is written into ``source_split`` (see
    ``RFAM_SPLIT_PROTOCOL``) and recorded in the manifest.

    Each family is capped at ``max_per_family`` records (default
    :data:`RFAM_MAX_PER_FAMILY`; ``None`` keeps every sequence) by sampling whole
    homology clusters, then the cluster split is applied. The cap and each family's
    largest-cluster fraction are recorded under ``extra.split_protocol``.
    """
    if len(families) < 2:
        raise ValueError("prepare_rfam_families requires at least two Rfam accessions")
    out_dir = Path(out_dir)
    records: list[SequenceRecord] = []
    source_files: list[Path] = []
    family_totals: dict[str, int] = {}
    for family in families:
        raw = Path(source_paths[family]) if source_paths and family in source_paths else (
            out_dir / "raw" / f"{family}.fa.gz"
        )
        if download and (source_paths is None or family not in source_paths):
            _http_download(RFAM_FASTA_URL.format(release=RFAM_RELEASE, family=family), raw)
        if not raw.is_file() or raw.stat().st_size == 0:
            raise FileNotFoundError(
                f"{raw} not found or empty. Run with download=True or pass source_paths."
            )
        family_records, family_totals[family] = _read_rfam_family(raw, family, max_per_family)
        if not family_records:
            raise ValueError(f"Rfam family {family} contained no sequences")
        for record in family_records:
            record.condition = family
            record.function_label = family
            record.meta.update({"source_file": str(raw), "rfam_family": family})
        records.extend(family_records)
        source_files.append(raw)
    records, split_protocol = _assign_rfam_splits(
        records, max_per_family=max_per_family, family_totals=family_totals
    )
    joined = "-".join(families)
    # The cap is part of a long name's hash, so differently capped sets do not collide.
    digest_input = joined if max_per_family is None else f"{joined}:max{max_per_family}"
    task = joined if len(joined) <= 80 else "multi-" + sha256_text(digest_input)[:12]
    return _finalize(
        "rfam",
        task,
        records,
        out_dir,
        RFAM_INFO,
        source_files=source_files,
        version=RFAM_RELEASE,
        extra=_rfam_extra(split_protocol, families=list(families)),
    )


def download_beacon(
    task: str, *, out_dir: str | Path = "data", revision: str | None = None
) -> Manifest:
    """Download one sequence-level BEACON task and keep its official splits."""
    repository = BEACON_TASKS.get(task)
    if repository is None:
        raise ValueError(
            f"Unsupported BEACON task {task!r}. Feasible tasks: {sorted(BEACON_TASKS)}. "
            "Pairwise contact and distance maps are not implemented."
        )
    return _prepare_huggingface_dataset(
        repository,
        None,
        dataset_name="beacon",
        out_dir=out_dir,
        modality="RNA",
        info=BEACON_INFO,
        task_name=task,
        revision=revision,
    )


def prepare_beacon(
    task: str,
    csv_path: str | Path,
    *,
    out_dir: str | Path = "data",
    source_split: str | None = None,
    source_repository: str | None = None,
    source_revision: str | None = None,
) -> Manifest:
    """Prepare a local BEACON-style RNA table with official splits.

    Classification tables use ``sequence`` and ``label``. Secondary-structure
    tables may also include ``dot_bracket``, which is stored as the 3-class
    structure target used by the RNA structure head.
    """
    records, source_files = _read_partitioned_csv(
        csv_path, modality="RNA", source_split=source_split
    )
    _apply_dot_bracket(records)
    return _finalize(
        "beacon",
        task,
        records,
        Path(out_dir),
        BEACON_INFO,
        source_files=source_files,
        extra=_source_extra(source_repository, source_revision),
    )


def _is_nt_table(path: Path) -> bool:
    return path.name.lower().endswith(".parquet") or _is_table(path)


def _nt_input_files(
    source: Path, task: str, source_split: str | None
) -> list[tuple[str, Path]]:
    """Find the ``(split, file)`` pairs of a local copy of one NT task.

    ``source`` is one table, a directory holding ``train``/``test`` tables, or a copy
    of the dataset repository (a directory holding a ``<task>`` folder of them).
    """
    if source.is_file():
        files = [source]
    elif source.is_dir():
        root = source / task if (source / task).is_dir() else source
        files = sorted(
            candidate
            for candidate in root.iterdir()
            if candidate.is_file()
            and _is_nt_table(candidate)
            and _infer_split(candidate) != "unspecified"
        )
        if not files:
            raise FileNotFoundError(
                f"No train/test parquet, CSV or TSV files found in {root}"
            )
    else:
        raise FileNotFoundError(f"Adapter input not found: {source}")
    pairs = [
        (_infer_split(path, source_split if len(files) == 1 else None), path) for path in files
    ]
    for split, path in pairs:
        if split == "unspecified":
            raise ValueError(f"Cannot tell which split {path} is; pass source_split")
    counts = Counter(split for split, _ in pairs)
    repeated = sorted(split for split, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(f"More than one file for the {repeated} split in {source}")
    order = {"train": 0, "validation": 1, "test": 2}
    return sorted(pairs, key=lambda pair: order[pair[0]])


def _download_nt(task: str, out_dir: Path, revision: str) -> list[tuple[str, Path]]:
    """Fetch the pinned train and test parquet files of one task into ``data/raw/nt``."""
    return [
        (
            split,
            _http_download(
                NT_FILE_URL.format(
                    repository=NT_REPOSITORY, revision=revision, task=task, split=split
                ),
                out_dir / "raw" / "nt" / revision / task / f"{split}.parquet",
            ),
        )
        for split in NT_SPLITS
    ]


def _nt_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of one NT table. Parquet needs ``pyarrow`` (the ``data`` extra); CSV does not."""
    if path.name.lower().endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Reading Nucleotide Transformer parquet files requires "
                "`pip install -e '.[data]'`."
            ) from exc
        columns = pq.read_table(path).to_pydict()
        return [
            dict(zip(columns, values, strict=True))
            for values in zip(*columns.values(), strict=True)
        ]
    delimiter = _table_delimiter(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as zipped:
            return list(csv.DictReader(zipped, delimiter=delimiter))
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def _nt_records(task: str, split: str, path: Path) -> list[SequenceRecord]:
    rows = _nt_rows(path)
    if not rows:
        raise ValueError(f"{path} has no rows")
    missing = {"sequence", "label"} - set(rows[0])
    if missing:
        raise ValueError(f"{path} lacks the column(s) {sorted(missing)}")
    records: list[SequenceRecord] = []
    for index, row in enumerate(rows):
        sequence = str(row["sequence"] or "").strip()
        if not sequence or row["label"] in (None, ""):
            raise ValueError(f"{path} row {index} has no sequence or no label")
        try:
            label = int(row["label"])
        except ValueError as exc:
            raise ValueError(f"{path} row {index} has a non-integer label {row['label']!r}") from exc
        if row.get("task") not in (None, "") and str(row["task"]) != task:
            raise ValueError(f"{path} row {index} belongs to task {row['task']!r}, not {task!r}")
        name = str(row["name"]) if row.get("name") not in (None, "") else None
        located = _NT_NAME.match(name) if name else None
        meta = {
            "source_split": split,
            "source_repository": NT_REPOSITORY,
            "source_config": task,
        }
        if name:
            meta["source_name"] = name
        records.append(
            SequenceRecord(
                sequence=sequence,
                modality="DNA",
                species="homo_sapiens",
                function_label=label,
                chrom=located["chrom"] if located else None,
                start=int(located["start"]) if located else None,
                end=int(located["end"]) if located else None,
                record_id=f"nt:{task}:{split}:{index}",
                meta=meta,
            )
        )
    return records


def prepare_nt(
    task: str,
    out_dir: str | Path = "data",
    revision: str | None = NT_REVISION,
    input_path: str | Path | None = None,
    *,
    source_split: str | None = None,
) -> Manifest:
    """Prepare one revised Nucleotide Transformer downstream task with its official splits.

    Without ``input_path`` the task's ``train`` and ``test`` parquet files are fetched
    from the pinned dataset commit (``revision``, default :data:`NT_REVISION`) into
    ``data/raw/nt``. The benchmark has no validation split and none is made here. With
    ``input_path`` (one table, a folder of ``train``/``test`` tables, or a copy of the
    dataset repository) the local files are read instead; ``revision`` is then the
    commit the copy is declared to come from, and the manifest records
    ``source_origin: local_input`` with a SHA-256 of every file.

    Every sequence is human DNA. ``label`` becomes ``function_label`` (an int), and the
    ``chrom:start-end|label`` name becomes ``chrom``/``start``/``end`` (the held-out test
    chromosomes are chr20 and chr21). Names repeat inside a split, so ``record_id`` is
    the row index.
    """
    if task not in NT_TASKS:
        raise ValueError(
            f"Unsupported Nucleotide Transformer task {task!r}. Tasks: {list(NT_TASKS)}"
        )
    revision = revision or NT_REVISION
    out_dir = Path(out_dir)
    if input_path is None:
        files = _download_nt(task, out_dir, revision)
        origin = "download"
    else:
        files = _nt_input_files(Path(input_path), task, source_split)
        origin = "local_input"
    records: list[SequenceRecord] = []
    for split, path in files:
        records.extend(_nt_records(task, split, path))
    return _finalize(
        "nt",
        task,
        records,
        out_dir,
        NT_INFO,
        source_files=[path for _, path in files],
        version=revision,
        extra={
            "source_reference": f"hf://{NT_REPOSITORY}/{task}",
            "source_repository": NT_REPOSITORY,
            "source_revision": revision,
            "source_origin": origin,
        },
    )


def _finalize(
    dataset: str,
    task: str,
    records: list[SequenceRecord],
    out_dir: Path,
    info: dict,
    *,
    source_files: list[Path],
    version: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Manifest:
    processed = out_dir / "processed" / f"{dataset}__{task}.jsonl"
    processed.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, str(processed))

    partitions = Counter(
        str(record.meta.get("source_split", "unspecified")) for record in records
    )
    def safe_source_name(path: Path) -> str:
        try:
            return path.resolve().relative_to(out_dir.resolve()).as_posix()
        except ValueError:
            return path.name

    source_checksums = {
        safe_source_name(path): sha256_file(path)
        for path in source_files
        if path.is_file()
    }
    manifest = Manifest(
        name=f"{dataset}/{task}",
        source_url=info.get("source_url"),
        license=info.get("license"),
        version=version,
        description=info.get("citation", ""),
        n_records=len(records),
        content_sha256=sha256_file(processed),
        preprocessing={
            "reader": "ingest",
            "source_files": [safe_source_name(path) for path in source_files],
        },
        split_stats={"source_partitions": dict(sorted(partitions.items()))},
        extra={"source_checksums": source_checksums, **(extra or {})},
    )
    manifest.write(out_dir / "manifests" / f"{dataset}__{task}.json")
    return manifest
