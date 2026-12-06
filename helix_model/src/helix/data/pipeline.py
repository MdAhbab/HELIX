"""High-level data orchestration: prepare, split, and build dataloaders.

Ties the pieces together so scripts and the trainer request datasets in one call.
Label vocabularies (domain, function) are built once and shared across the
train/val/test splits so ids are consistent.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset, LabelVocab
from helix.data.manifest import Manifest, sha256_file
from helix.data.schema import SequenceRecord, read_jsonl, write_jsonl
from helix.data.splits import grouped_split, split_stats
from helix.data.synthetic import SyntheticSpec, generate_synthetic_records
from helix.utils.seeding import seed_worker

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "validation": "validation",
    "valid": "validation",
    "val": "validation",
    "dev": "validation",
    "test": "test",
}


_NON_OFFICIAL_SPLITS = {"", "none", "unspecified", "na"}


def _source_split(record: SequenceRecord) -> str | None:
    """Return a normalized official split, or ``None`` when the record has none.

    ``unspecified`` is an explicit non-partition (Rfam FASTA). Any other unknown
    label is an error so a typo cannot fall through into a fresh shuffle.
    """
    raw = record.meta.get("source_split")
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in _NON_OFFICIAL_SPLITS:
        return None
    normalized = _SPLIT_ALIASES.get(text)
    if normalized is None:
        raise ValueError(
            f"Unknown source_split {raw!r} on record {record.record_id or '<no id>'}. "
            "Expected train, validation/dev, test, or unspecified."
        )
    return normalized


def _official_partitions(
    records: list[SequenceRecord],
) -> tuple[list[SequenceRecord], list[SequenceRecord], list[SequenceRecord]] | None:
    """Use official splits when any record carries one. Never reshuffle those rows."""
    normalized = [_source_split(record) for record in records]
    if not any(split is not None for split in normalized):
        return None
    if any(split is None for split in normalized):
        raise ValueError(
            "Prepared data mixes official source splits with missing or unknown "
            "source_split labels"
        )
    buckets: dict[str, list[SequenceRecord]] = {"train": [], "validation": [], "test": []}
    for record, split in zip(records, normalized, strict=True):
        buckets[str(split)].append(record)
    return buckets["train"], buckets["validation"], buckets["test"]


_GROUP_FIELDS = {
    "species": "species",
    "chromosome": "chrom",
    "chrom": "chrom",
    "homology": "ortholog_group",
    "ortholog": "ortholog_group",
}


def _require_group_metadata(records: list[SequenceRecord], group_key: str | None) -> None:
    """Fail closed when a grouped split would merge or shuffle records silently.

    A missing species would put every such record in one ``unknown`` group, and a
    missing chromosome or homology id would fall back to one group per record.
    """
    if group_key is None:
        return
    field = _GROUP_FIELDS.get(group_key)
    if field is None:
        raise ValueError(f"Unknown split_group_key: {group_key!r}")
    missing = sum(1 for record in records if not getattr(record, field))
    if missing:
        raise ValueError(
            f"data.split_group_key={group_key!r} needs {field!r} on every record, but "
            f"{missing} of {len(records)} records lack it. Prepared benchmarks carry "
            "official source_split labels instead (Rfam: within-family homology clusters)."
        )


def prepare_synthetic(
    out_dir: str | Path = "data",
    spec: SyntheticSpec | None = None,
) -> tuple[list[SequenceRecord], Manifest]:
    """Generate the synthetic corpus, persist it, and write a manifest."""
    spec = spec or SyntheticSpec()
    records = generate_synthetic_records(spec)
    out_dir = Path(out_dir)
    processed = out_dir / "processed" / "synthetic.jsonl"
    processed.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, str(processed))
    manifest = Manifest(
        name="synthetic",
        source_url=None,
        license="generated",
        description="Synthetic DNA/RNA corpus with planted motifs and domain nuisance.",
        n_records=len(records),
        content_sha256=sha256_file(processed),
        preprocessing={"spec": spec.__dict__},
        split_stats={"source_partitions": {"unspecified": len(records)}},
    )
    manifest.write(out_dir / "manifests" / "synthetic.json")
    return records, manifest


def build_datasets(
    records: list[SequenceRecord],
    config: DataConfig,
    *,
    seed: int = 0,
    emit_positive: bool = False,
    n_motif_types: int = 0,
    apply_masking: bool = True,
    keep_modalities: set[str] | None = None,
) -> tuple[HelixDataset, HelixDataset, HelixDataset]:
    """Grouped-split records and wrap them in datasets sharing one label space.

    Records that carry an official ``source_split`` keep that partition, including
    when validation or test is absent. A grouped shuffle is used only when no
    record has an official split. That shuffle uses ``config.split_seed`` when set,
    so runs with different training seeds can share one split; otherwise ``seed``.
    ``config.split_pin`` fixes chosen groups to a split before that shuffle.
    ``apply_masking=False`` yields clean (unmasked) inputs for downstream workflows.
    ``keep_modalities`` (upper-case names) drops other modalities *after* the split,
    so a modality ablation keeps the partition of the full record set.
    """
    official = _official_partitions(records)
    if official is not None:
        train_r, val_r, test_r = official
    else:
        _require_group_metadata(records, config.split_group_key)
        train_r, val_r, test_r = grouped_split(
            records,
            config.split_group_key,
            config.val_fraction,
            config.test_fraction,
            seed=config.split_seed if config.split_seed is not None else seed,
            pin=config.split_pin,
        )
        n_groups = len({record.group_key(config.split_group_key) for record in records})
        for name, fraction, part in (
            ("validation", config.val_fraction, val_r),
            ("test", config.test_fraction, test_r),
        ):
            if fraction > 0 and not part:
                raise ValueError(
                    f"Grouped split by {config.split_group_key or 'record'} left the {name} "
                    f"split empty ({n_groups} group(s)). Add groups, give the data official "
                    "source_split labels, or choose another data.split_group_key."
                )
    if keep_modalities is not None:

        def keep(part):
            return [r for r in part if (r.modality or "UNKNOWN").upper() in keep_modalities]

        train_r, val_r, test_r = keep(train_r), keep(val_r), keep(test_r)
        for name, fraction, part in (
            ("train", 1.0, train_r),
            ("validation", config.val_fraction, val_r),
            ("test", config.test_fraction, test_r),
        ):
            if fraction > 0 and not part:
                raise ValueError(
                    f"The {name} split has no {sorted(keep_modalities)} records after the "
                    "modality filter (data.include_modalities)."
                )
        records = train_r + val_r + test_r
    # Build shared vocabularies from all records so ids are stable across splits.
    domain_vocab = LabelVocab.build(
        (r.species or r.condition or "unknown") for r in records
    )
    function_vocab = LabelVocab.build_sorted(
        r.function_label for r in records if r.function_label is not None
    )

    def make(recs, training):
        return HelixDataset(
            recs,
            config,
            training=training,
            seed=seed,
            domain_vocab=domain_vocab,
            function_vocab=function_vocab,
            emit_positive=emit_positive,
            n_motif_types=n_motif_types,
            apply_masking=apply_masking,
        )

    return make(train_r, True), make(val_r, False), make(test_r, False)


def build_dataloader(
    dataset: HelixDataset,
    config: DataConfig,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
) -> DataLoader:
    """Construct a reproducible DataLoader with the HELIX collator."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=Collator(config.pad_to_multiple),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
        persistent_workers=config.num_workers > 0,
    )


def load_records(path: str | Path) -> list[SequenceRecord]:
    """Load a prepared JSONL corpus."""
    return read_jsonl(str(path))


def compute_split_stats(records, config: DataConfig, seed: int = 0) -> dict:
    """Return leakage-check statistics for a grouped split (used by prepare/tests)."""
    split_seed = config.split_seed if config.split_seed is not None else seed
    train, val, test = grouped_split(
        records,
        config.split_group_key,
        config.val_fraction,
        config.test_fraction,
        split_seed,
        pin=config.split_pin,
    )
    return split_stats(train, val, test, config.split_group_key, pin=config.split_pin)
