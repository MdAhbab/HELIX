"""Motif interpretability: PWM/MEME export, seqlets, attribution, full export."""

from __future__ import annotations

import numpy as np
import torch

from helix.interpret.pwm import PWM, pwm_from_counts, write_meme
from helix.interpret.seqlets import aggregate_to_pwm


def test_pwm_consensus_and_meme(tmp_path):
    probs = np.eye(4)[[0, 1, 2, 3]]  # ACGT one-hot rows
    pwm = PWM(name="m1", probs=probs)
    assert pwm.consensus() == "ACGT"
    assert pwm.total_ic() > 7.0  # ~2 bits/pos * 4 positions
    path = write_meme([pwm], tmp_path / "m.meme")
    text = path.read_text()
    assert "MEME version 4" in text and "MOTIF m1" in text


def test_pwm_from_counts_normalised():
    counts = np.array([[10, 0, 0, 0], [0, 5, 5, 0]], dtype=float)
    probs = pwm_from_counts(counts, pseudocount=0.5)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_aggregate_seqlets():
    windows = [np.array([4, 5, 6]) for _ in range(5)]  # A C G repeated
    pwm = aggregate_to_pwm(windows, "s", width=3)
    assert pwm is not None and pwm.consensus() == "ACG"


def test_export_motifs_writes_files(model, datasets, tiny_config, tmp_path):
    from helix.interpret.export import export_motifs

    tr, _, _ = datasets
    summary = export_motifs(model, tr, tmp_path, tiny_config.data, torch.device("cpu"), max_examples=16)
    assert summary["n_filters"] == model.config.motif_module.n_filters
    assert (tmp_path / "filters.meme").exists()
    assert (tmp_path / "motif_metrics.json").exists()


def test_attribution_shapes(model, batch):
    from helix.interpret.attribution import contribution_scores

    phi, per_pos = contribution_scores(model, batch["input_ids"], batch["attention_mask"])
    b, length = batch["input_ids"].shape
    assert phi.shape == (b, length, model.config.motif_module.n_filters)
    assert per_pos.shape == (b, length)
