"""Unit tests for Stage 1 per-modality ratio control, Wave 2A/2B configs, and diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from helix.baselines.cnn import CnnCollator, build_cnn
from helix.baselines.helix_ckpt import HelixCollator, HelixEncoder
from helix.build import build_model
from helix.config import load_config
from helix.data.dataset import HelixDataset
from helix.data.schema import SequenceRecord
from helix.eval.ablations import EXPERIMENT_MATRIX, make_ablation_config
from helix.eval.diagnostics import (
    SequenceRegressor,
    evaluate_clustering,
    evaluate_rc_symmetry,
    evaluate_regression_probe,
    evaluate_snp_sensitivity,
    evaluate_token_structure_probe,
    extract_encoder_embeddings,
    fit_regression_model,
    representation_geometry,
)
from helix.eval.metrics import regression_metrics
from helix.losses.composite import compute_composite_loss
from helix.losses.ratio import ratio_loss
from helix.model import HelixModel
from helix.vocab import CLS_ID, PAD_ID, SEP_ID, T_ID, U_ID, Modality, Strand


def _mixed_batch(seed: int = 0, lengths=(48, 44, 40, 36), width: int = 56):
    g = torch.Generator().manual_seed(seed)
    b = len(lengths)
    ids = torch.full((b, width), PAD_ID, dtype=torch.long)
    modality = torch.zeros(b, width, dtype=torch.long)
    strand = torch.zeros(b, width, dtype=torch.long)
    for row, n in enumerate(lengths):
        bases = torch.randint(4, 8, (n - 2,), generator=g)
        rna = row % 2 == 1
        if rna:
            bases[bases == T_ID] = U_ID
        ids[row, 0] = CLS_ID
        ids[row, 1 : n - 1] = bases
        ids[row, n - 1] = SEP_ID
        modality[row, :n] = Modality.RNA if rna else Modality.DNA
        strand[row, :n] = Strand.UNKNOWN
    return ids, ids.ne(PAD_ID), modality, strand


# ===================================================== per-modality ratio loss =====
def test_per_modality_ratio_loss_penalizes_asymmetric_dna_rna_split():
    """Global ratio loss can be fooled when DNA collapses (low F) and RNA over-segments (high F).

    Per-modality ratio loss must strongly penalize that split and send opposite-sign
    gradients to DNA vs RNA boundary probabilities.
    """
    b, length = 4, 48
    mask = torch.ones(b, length, dtype=torch.bool)
    modality = torch.zeros(b, length, dtype=torch.long)
    modality[0:2, :] = Modality.DNA
    modality[2:4, :] = Modality.RNA

    # Target cr=4 (F*=0.25). Give DNA F=0.05 (collapsed) and RNA F=0.45 (over-segmented):
    # Global mean F = 0.25 (looks "perfect"!), while each modality is wildly off-target.
    probs = torch.zeros(b, length, requires_grad=True)
    with torch.no_grad():
        probs[0:2, :] = 0.05
        probs[2:4, :] = 0.45
    boundaries = torch.zeros(b, length)
    boundaries[0:2, ::20] = 1.0  # ~0.05
    boundaries[2:4, ::2] = 1.0   # ~0.50

    loss_global = ratio_loss(
        boundaries, probs, mask, target_compression=4.0, modality=modality, per_modality=False
    )
    loss_per_mod = ratio_loss(
        boundaries, probs, mask, target_compression=4.0, modality=modality, per_modality=True
    )
    assert float(loss_per_mod.detach()) > float(loss_global.detach()) + 0.05

    loss_per_mod.backward()
    assert probs.grad is not None
    # DNA is under-segmented (F=0.05 < 0.25) -> dL/dG < 0 -> pushes probs UP
    assert float(probs.grad[0:2].mean()) < -1e-4
    # RNA is over-segmented (F=0.50 > 0.25) -> dL/dG > 0 -> pushes probs DOWN
    assert float(probs.grad[2:4].mean()) > 1e-4


def test_per_modality_ratio_loss_matches_global_on_single_modality():
    mask = torch.ones(2, 32, dtype=torch.bool)
    probs = torch.full((2, 32), 0.3, requires_grad=True)
    bnd = torch.zeros(2, 32)
    bnd[:, ::4] = 1.0
    for mod_id in (Modality.DNA, Modality.RNA):
        mod = torch.full((2, 32), mod_id, dtype=torch.long)
        lg = ratio_loss(bnd, probs, mask, target_compression=4.0, modality=mod, per_modality=False)
        lp = ratio_loss(bnd, probs, mask, target_compression=4.0, modality=mod, per_modality=True)
        assert torch.allclose(lg, lp, atol=1e-6)


def test_composite_loss_logs_cr_dna_and_cr_rna():
    cfg = load_config("tiny", overrides={
        "model": {"tokenizer": {"rc_symmetric_dna_only": True, "target_compression": 4.0}},
        "loss": {
            "per_modality_ratio_loss": True,
            "lambda_sigreg": 0.0,
            "lambda_nce": 0.0,
            "lambda_vicreg": 0.0,
        },
    })
    model = HelixModel(cfg.model)
    ids, mask, mod, strand = _mixed_batch()
    labels = ids.clone()
    labels[~mask] = -100
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "modality": mod,
        "strand": strand,
        "mlm_labels": labels,
    }
    out = model(ids, mask, mod, strand)
    loss_out = compute_composite_loss(
        out, batch, cfg.loss, target_compression=cfg.model.tokenizer.target_compression
    )
    assert torch.isfinite(loss_out.total)
    assert "cr_dna" in loss_out.terms and "cr_rna" in loss_out.terms
    assert float(loss_out.terms["cr_dna"]) >= 1.0
    assert float(loss_out.terms["cr_rna"]) >= 1.0
    loss_out.total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


# ===================================================== Wave 2A / 2B configs =====
@pytest.mark.parametrize("group", ["v2_wave2a", "v2_wave2b_hybrid_cr4", "v2_wave2b_attn_cr4"])
def test_wave2_experiment_matrix_configs_build_and_step(group):
    base = load_config("tiny")
    ids, mask, mod, strand = _mixed_batch(lengths=(36, 32), width=40)
    labels = ids.clone()
    labels[~mask] = -100
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "modality": mod,
        "strand": strand,
        "mlm_labels": labels,
    }
    for cond in EXPERIMENT_MATRIX[group]:
        cfg = make_ablation_config(base, cond)
        assert cfg.loss.lambda_sigreg == 0.0, f"{cond} must be SIGReg-free"
        if cond.endswith("_no_per_mod_ratio"):
            assert cfg.loss.per_modality_ratio_loss is False
        elif not cond.endswith("single_base") and "fixed_chunk" not in cond:
            assert cfg.loss.per_modality_ratio_loss is True
        model = build_model(cfg, initialize_motifs=False)
        out = model(ids, mask, mod, strand)
        loss_out = compute_composite_loss(
            out, batch, cfg.loss, target_compression=cfg.model.tokenizer.target_compression
        )
        assert torch.isfinite(loss_out.total), f"{cond} produced non-finite loss"
        loss_out.total.backward()


# ===================================================== diagnostics & metrics =====
def test_regression_metrics_exact_and_noisy():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    perfect = regression_metrics(y, y)
    assert perfect["mse"] == pytest.approx(0.0)
    assert perfect["rmse"] == pytest.approx(0.0)
    assert perfect["mae"] == pytest.approx(0.0)
    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["pearson"] == pytest.approx(1.0)
    assert perfect["spearman"] == pytest.approx(1.0)

    noisy = regression_metrics(y, y + np.array([0.1, -0.1, 0.2, -0.2, 0.0]))
    assert noisy["rmse"] == pytest.approx(np.sqrt(noisy["mse"]))
    assert 0.9 < noisy["r2"] < 1.0


def test_clustering_and_geometry_on_separated_clusters():
    rng = np.random.default_rng(0)
    centers = np.array([[5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]])
    xs, ys = [], []
    for c in range(3):
        xs.append(centers[c] + rng.normal(0, 0.1, size=(20, 4)))
        ys.append(np.full(20, c))
    x = np.vstack(xs).astype(np.float32)
    y = np.concatenate(ys)

    geom = representation_geometry(x, y, seed=0)
    assert geom["effective_rank"] > 2.0
    assert geom["cosine_separation_margin"] > 0.8

    res = evaluate_clustering(x, y, train_embeddings=x, train_labels=y, seed=0, include_pca2d=True)
    assert res["kmeans"]["ari"] == pytest.approx(1.0)
    assert res["kmeans"]["purity"] == pytest.approx(1.0)
    assert res["agglomerative_cosine"]["nmi"] == pytest.approx(1.0)
    assert res["silhouette_cosine"] > 0.8
    assert res["knn1_accuracy"] == pytest.approx(1.0)
    assert res["knn5_accuracy"] == pytest.approx(1.0)
    assert len(res["pca2d"]["x"]) == len(y)


def test_regression_probe_recovers_linear_signal():
    rng = np.random.default_rng(7)
    w = np.array([2.0, -1.5, 0.5, 0.0, 3.0, -0.8])
    x_tr = rng.normal(size=(120, 6))
    x_va = rng.normal(size=(40, 6))
    x_te = rng.normal(size=(40, 6))
    y_tr = x_tr @ w + rng.normal(0, 0.05, size=120)
    y_va = x_va @ w + rng.normal(0, 0.05, size=40)
    y_te = x_te @ w + rng.normal(0, 0.05, size=40)
    out = evaluate_regression_probe(x_tr, y_tr, x_va, y_va, x_te, y_te)
    assert out["test"]["r2"] > 0.99
    assert out["test"]["spearman"] > 0.98
    assert out["test"]["pearson"] > 0.99


def test_rc_symmetry_snp_sensitivity_and_structure_probe():
    cfg = load_config("tiny", overrides={
        "model": {
            "tokenizer": {
                "rc_symmetric_router": True,
                "rc_symmetric_dna_only": True,
                "target_compression": 4.0,
            },
            "motif_module": {"condition_routing": False},
        }
    })
    model = build_model(cfg, initialize_motifs=False).eval()
    device = torch.device("cpu")
    dna_seqs = ["ACGTACGTGGGGCCCCATATACGTACGT" * 2, "TTTTCCCCAAAAGGGGACGTACGTACGT" * 2]
    rna_seqs = ["ACGUACGUGGGGCCCCAUAUACGUACGU" * 2, "UUUUCCCCAAAAGGGGACGUACGUACGU" * 2]

    rc_dna = evaluate_rc_symmetry(model, dna_seqs, "DNA", cfg.data, device)
    rc_rna = evaluate_rc_symmetry(model, rna_seqs, "RNA", cfg.data, device)
    assert rc_dna["router_boundary_mirror_f1"] == pytest.approx(1.0)
    assert 0.0 <= rc_rna["router_boundary_mirror_f1"] <= 1.0
    assert rc_dna["mean_compression_ratio"] >= 1.0

    snp = evaluate_snp_sensitivity(model, dna_seqs, "DNA", cfg.data, device, seed=0)
    assert snp["n_mutations"] == 2.0
    assert snp["local_hidden_rel_delta_mean"] > 0.0
    assert 0.0 <= snp["boundary_flip_rate_mean"] <= 1.0

    # Per-base RNA secondary structure probe
    recs = [
        SequenceRecord(
            sequence="ACGUACGUGGGGCCCCAUAUACGU",
            modality="RNA",
            structure=[0, 1, 2, 0] * 6,
            record_id=f"r{i}",
        )
        for i in range(12)
    ]
    ds_tr = HelixDataset(recs[:8], cfg.data, training=False)
    ds_te = HelixDataset(recs[8:], cfg.data, training=False)
    sp = evaluate_token_structure_probe(model, ds_tr, ds_te, cfg.data, device, batch_size=4, max_tokens=200)
    assert "accuracy" in sp and "macro_f1" in sp and sp["n_test_tokens"] > 0


def test_sequence_regressor_and_fit_regression_model_helix_and_cnn():
    cfg = load_config("tiny")
    raw = build_model(cfg, initialize_motifs=False)
    device = torch.device("cpu")
    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list("ACGT"), size=32)) for _ in range(28)]
    ys = np.array([(s.count("G") + s.count("C")) / len(s) for s in seqs], dtype=np.float32)

    # HELIX encoder + SequenceRegressor
    enc = HelixEncoder(raw, Modality.DNA, Strand.UNKNOWN)
    col = HelixCollator(cfg.data.max_length - 2, "DNA", cfg.data.pad_to_multiple)
    emb = extract_encoder_embeddings(enc, col, seqs[:8], device, batch_size=4, amp=False)
    assert emb.shape == (8, cfg.model.backbone.hidden_size)
    reg = SequenceRegressor(enc, cfg.model.backbone.hidden_size, kind="helix", dropout=0.0)
    res_h = fit_regression_model(
        reg, col, seqs[:16], ys[:16], seqs[16:22], ys[16:22], seqs[22:], ys[22:],
        device, max_steps=4, batch_size=4, grad_accum=1, eval_every=2, patience=2, amp=False, seed=0,
    )
    assert np.isfinite(res_h["test"]["rmse"])

    # Scratch CNN regressor
    cnn = build_cnn(1, dropout=0.1)
    res_c = fit_regression_model(
        cnn, CnnCollator(64), seqs[:16], ys[:16], seqs[16:22], ys[16:22], seqs[22:], ys[22:],
        device, max_steps=4, batch_size=4, grad_accum=1, eval_every=2, patience=2, amp=False, seed=0,
    )
    assert np.isfinite(res_c["test"]["rmse"])


def test_flagship_g4_final_configs_load_cleanly():
    base = load_config("g4_helix_final")
    jepa = load_config("g4_helix_final_jepa")
    for cfg in (base, jepa):
        assert cfg.model.backbone.hidden_size == 512
        assert cfg.model.backbone.n_blocks == 12
        assert cfg.model.backbone.attn_every == 3
        assert cfg.model.tokenizer.target_compression == pytest.approx(4.0)
        assert cfg.model.tokenizer.rc_symmetric_dna_only is True
        assert cfg.loss.lambda_sigreg == pytest.approx(0.0)
        assert cfg.loss.per_modality_ratio_loss is True
        assert cfg.train.scheduler.name == "wsd"
        assert sum(s.steps for s in cfg.curriculum) == cfg.train.max_steps
        assert cfg.curriculum[-1].max_length == 4096
    assert base.model.heads.latent_predictor is False
    assert base.loss.lambda_jepa == pytest.approx(0.0)
    assert jepa.model.heads.latent_predictor is True
    assert jepa.loss.lambda_jepa == pytest.approx(0.1)


def test_resolution_adaptive_ft_and_length_extrapolation_load_helix(tmp_path):
    from helix.baselines.data import load_task
    from helix.baselines.helix_ckpt import load_helix
    from helix.baselines.registry import ModelSpec
    from helix.data.schema import write_jsonl

    cfg = load_config("tiny", overrides={
        "data": {"max_length": 64},
        "model": {
            "backbone": {"ssm_backend": "portable"},
            "tokenizer": {"target_compression": 4.0},
        },
    })
    raw = build_model(cfg, initialize_motifs=False)
    ckpt = tmp_path / "tiny_best.pt"
    torch.save({"config": cfg.to_dict(), "model": raw.state_dict(), "train_state": {"step": 5}}, ckpt)

    rows = [
        SequenceRecord(
            sequence=("ACGT" * 25),
            modality="DNA",
            function_label=str(i % 2),
            record_id=f"d_{i}",
            meta={"source_split": "train" if i < 16 else "test"},
        )
        for i in range(24)
    ]
    tpath = tmp_path / "long_task.jsonl"
    write_jsonl(rows, str(tpath))
    task = load_task(tpath)

    spec = ModelSpec(
        key="helix_r1p5_long",
        kind="helix",
        family="joint",
        loader="helix",
        max_tokens=122,
        max_nt=120,
        extra={
            "checkpoint_run": "tiny",
            "checkpoint_path": str(ckpt),
            "target_ratio_override": 1.5,
            "allow_length_extrapolation": True,
        },
    )
    loaded, collate = load_helix(spec, task)
    assert collate.max_nt == 120
    assert loaded.encoder.model.tokenizer.target_ratio_override == pytest.approx(1.5)
    assert loaded.encoder.checkpoint_info["effective_max_nt"] == 120

    batch = collate(["ACGT" * 25, "TGCA" * 25])
    assert batch["input_ids"].shape[1] >= 102
    loaded.encoder.train()
    hidden = loaded.encoder(**batch)
    loss = hidden.pow(2).mean()
    loss.backward()
    assert loaded.encoder.model.tokenizer.w_q.weight.grad is not None
    assert float(loaded.encoder.model.tokenizer.w_q.weight.grad.abs().sum()) > 0.0

    # Frozen router option leaves w_q / w_k frozen
    spec_frozen = ModelSpec(
        key="helix_r4_frozen",
        kind="helix",
        family="joint",
        loader="helix",
        max_tokens=64,
        max_nt=62,
        extra={
            "checkpoint_run": "tiny",
            "checkpoint_path": str(ckpt),
            "target_ratio_override": 4.0,
            "freeze_router": True,
        },
    )
    loaded_f, _ = load_helix(spec_frozen, task)
    assert not loaded_f.encoder.model.tokenizer.w_q.weight.requires_grad
    assert not loaded_f.encoder.model.tokenizer.w_k.weight.requires_grad
