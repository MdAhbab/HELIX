"""Shared pytest fixtures: a fast tiny config, synthetic data, and a small model."""

from __future__ import annotations

import pytest
import torch

from helix.config import load_config
from helix.data import SyntheticSpec, build_datasets, generate_synthetic_records
from helix.model import HelixModel
from helix.utils import seed_everything


@pytest.fixture
def tiny_config():
    cfg = load_config("tiny")
    cfg.device = "cpu"
    cfg.data.max_length = 64
    cfg.curriculum = []
    return cfg


@pytest.fixture
def synthetic(tiny_config):
    k = tiny_config.model.heads.motif_presence_dim
    recs = generate_synthetic_records(
        SyntheticSpec(n_records=32, n_motif_types=k, n_species=3, n_functions=3,
                      length_range=(40, 72), coding_fraction=0.3, seed=0)
    )
    return recs, k


@pytest.fixture
def datasets(tiny_config, synthetic):
    recs, k = synthetic
    return build_datasets(recs, tiny_config.data, seed=0, emit_positive=True, n_motif_types=k)


@pytest.fixture
def model(tiny_config, datasets):
    tr, _, _ = datasets
    tiny_config.model.heads.n_domains = max(2, tr.num_domains)
    tiny_config.model.heads.rna_structure = True
    seed_everything(0)
    return HelixModel(tiny_config.model)


@pytest.fixture
def batch(tiny_config, datasets):
    from helix.data import build_dataloader

    tr, _, _ = datasets
    dl = build_dataloader(tr, tiny_config.data, batch_size=6, shuffle=False, seed=0)
    return next(iter(dl))


@pytest.fixture(autouse=True)
def _seed():
    seed_everything(0)
    yield
    torch.set_grad_enabled(True)
