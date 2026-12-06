"""Run assembly helpers shared by the CLI and scripts.

Centralises the fiddly-but-important step of building datasets and a model whose head
dimensions (number of domains, motif label set) match the data actually loaded, so no
script has to re-derive it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from helix.config.schema import HelixConfig
from helix.data.dataset import HelixDataset
from helix.data.pipeline import build_datasets, prepare_synthetic
from helix.data.schema import SequenceRecord, read_jsonl
from helix.data.synthetic import SyntheticSpec
from helix.model.helix import HelixModel


@dataclass
class RunData:
    train: HelixDataset
    val: HelixDataset
    test: HelixDataset
    n_motif_types: int
    records: list[SequenceRecord]


def make_synthetic_records(config: HelixConfig, *, n_records: int | None = None) -> tuple[list, int]:
    """Generate synthetic records aligned to the model's motif-presence head size."""
    k = config.model.heads.motif_presence_dim
    spec = SyntheticSpec(
        n_records=n_records or 512,
        n_motif_types=k,
        n_species=4,
        n_functions=4,
        length_range=(config.data.min_length + 16, max(64, config.data.max_length // 2)),
        seed=config.seed,
    )
    from helix.data.synthetic import generate_synthetic_records

    return generate_synthetic_records(spec), k


def load_records(
    config: HelixConfig,
    data_path: str | Path | None,
    n_records: int | None = None,
    *,
    synthetic: bool = False,
):
    """Load an explicit JSONL corpus or an explicitly requested synthetic fixture."""
    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        records = read_jsonl(str(path))
        motif_ids = [
            motif
            for record in records
            for motif in (record.motif_labels or [])
            if motif >= 0
        ]
        return records, (max(motif_ids) + 1 if motif_ids else 0)
    if synthetic:
        return make_synthetic_records(config, n_records=n_records)
    raise ValueError("A prepared --data JSONL is required. Use --synthetic only for smoke tests.")


def build_run_data(
    config: HelixConfig,
    data_path: str | Path | None = None,
    *,
    emit_positive: bool = True,
    n_records: int | None = None,
    synthetic: bool = False,
    apply_masking: bool = True,
    augment_train: bool = True,
    filter_modalities: bool = True,
) -> RunData:
    """Load records and build the train/val/test datasets.

    ``augment_train`` keeps random crops and reverse-complement augmentation on the
    training split (pre-training). Downstream workflows pass
    ``config.eval.train_augmentation`` (default False) so their training features are
    built exactly like their test features.

    ``data.include_modalities`` is a pre-training filter: the corpus is split as a
    whole first and each split then keeps only those modalities, so a DNA-only or
    RNA-only run uses the joint run's species partition (and its ``split_pin``).
    Downstream workflows pass ``filter_modalities=False``: a modality-ablated
    checkpoint is still evaluated on every task.
    """
    config.data.aux_track_dim = config.model.embedding.aux_track_dim
    records, k = load_records(config, data_path, n_records, synthetic=synthetic)
    all_records, allowed = records, None
    if filter_modalities and config.data.include_modalities:
        allowed = {value.upper() for value in config.data.include_modalities}
        records = [
            record
            for record in records
            if (record.modality or "UNKNOWN").upper() in allowed
        ]
        if not records:
            raise ValueError(
                f"No records match data.include_modalities={sorted(allowed)}"
            )
    train, val, test = build_datasets(
        all_records,
        config.data,
        seed=config.seed,
        emit_positive=emit_positive,
        n_motif_types=k,
        apply_masking=apply_masking,
        keep_modalities=allowed,
    )
    train.augment = augment_train
    return RunData(train=train, val=val, test=test, n_motif_types=k, records=records)


def adapt_config_to_data(config: HelixConfig, data: RunData) -> None:
    """Set data-dependent head dimensions in place (n_domains; motif label set)."""
    config.model.heads.n_domains = max(config.model.heads.n_domains, data.train.num_domains)
    if data.n_motif_types > 0:
        config.model.heads.motif_presence_dim = data.n_motif_types


def build_model(config: HelixConfig, *, initialize_motifs: bool = True) -> HelixModel:
    """Build the model; with ``motif_module.init: database`` prime the PWM bank.

    Evaluation passes ``initialize_motifs=False``: the checkpoint overwrites the bank
    anyway, its filter origins come from the checkpoint metadata, and the motif files
    need not exist on the evaluation machine.
    """
    model = HelixModel(config.model)
    model.compute_dtype = config.dtype  # evaluation autocasts with the training dtype
    if initialize_motifs and config.model.motif_module.init == "database":
        from helix.model.motif_init import initialize_pwm_bank

        initialize_pwm_bank(model.motif_module, config.model.motif_module)
    return model


def motif_init_metadata(model) -> list[dict] | None:
    """Per-filter origins of a database-primed PWM bank (``None`` for random init)."""
    module = getattr(model, "_orig_mod", model)  # unwrap torch.compile
    return getattr(module.motif_module, "filter_sources", None)


def prepare_run(
    config: HelixConfig,
    data_path: str | Path | None = None,
    *,
    emit_positive: bool = True,
    n_records: int | None = None,
    synthetic: bool = False,
) -> tuple[HelixModel, RunData]:
    """One-call assembly: data + dimension-adapted model.

    Seeds every generator with ``config.seed`` first, so the model initialisation is a
    function of the seed. (Before this, ``helix train`` built the model unseeded and only
    the Trainer seeded afterwards: data order and masking followed the seed, the initial
    weights did not.)
    """
    from helix.utils.seeding import seed_everything

    seed_everything(config.seed, deterministic=config.deterministic)
    data = build_run_data(
        config,
        data_path,
        emit_positive=emit_positive,
        n_records=n_records,
        synthetic=synthetic,
    )
    adapt_config_to_data(config, data)
    model = build_model(config)
    return model, data


def prepare_synthetic_corpus(config: HelixConfig, out_dir: str | Path = "data"):
    """Persist a synthetic corpus + manifest (the `prepare` verb for the smoke workflow)."""
    k = config.model.heads.motif_presence_dim
    spec = SyntheticSpec(n_records=512, n_motif_types=k, n_species=4, n_functions=4, seed=config.seed)
    return prepare_synthetic(out_dir, spec)
