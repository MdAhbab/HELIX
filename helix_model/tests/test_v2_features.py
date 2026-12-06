"""Unit tests for HELIX-v2 novelty & efficiency features and backward compatibility."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from helix.build import build_model
from helix.config import load_config
from helix.config.loader import _validate_config
from helix.config.schema import BackboneConfig, MotifModuleConfig, TokenizerConfig
from helix.data.augment import make_positive_view
from helix.data.dataset import HelixDataset
from helix.data.schema import SequenceRecord
from helix.eval.ablations import EXPERIMENT_MATRIX, make_ablation_config
from helix.losses.composite import compute_composite_loss
from helix.losses.rc_consistency import rc_consistency_loss
from helix.model import HelixModel
from helix.model.motif_module import MotifModule
from helix.model.rc import reverse_complement_view
from helix.model.tokenizer import (
    DynamicChunkTokenizer,
    compute_intra_segment_offsets,
)
from helix.train.optim import split_weight_decay
from helix.utils import seed_everything
from helix.vocab import A_ID, C_ID, CLS_ID, G_ID, MASK_ID, PAD_ID, SEP_ID, T_ID, U_ID, Modality, Strand


def _mixed_batch(seed: int = 0, lengths=(54, 48, 38, 30), width: int = 60):
    """[CLS] bases [SEP] batch with DNA (rows 0, 2) and RNA (rows 1, 3)."""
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
        strand[row, :n] = Strand.FORWARD if row < 2 else Strand.UNKNOWN
    return ids, ids.ne(PAD_ID), modality, strand


# ===================================================== backward compatibility =====
def test_v1_defaults_add_no_extra_parameters_or_state_keys():
    cfg = load_config("tiny")
    model = HelixModel(cfg.model)
    keys = set(model.state_dict())
    for forbidden in ("up_pos_left", "down_pos_left", "local_refiner", "film_proj", "q_norm", "ls1"):
        assert not any(forbidden in k for k in keys), f"unexpected v2 key in v1 model: {forbidden}"
    assert model.local_skip_gate is not None
    assert model.local_refiner is None


def test_phase1_checkpoint_loads_strictly_if_present():
    ckpt = (
        Path(__file__).resolve().parents[2]
        / "cloud"
        / "_bundle"
        / "helix-ckpt-g4"
        / "helix-final-seed0__best.pt"
    )
    if not ckpt.is_file():
        pytest.skip("Phase 1 checkpoint bundle not present locally")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    from helix.config.schema import HelixConfig

    cfg = HelixConfig.from_dict(payload["config"])
    cfg.model.backbone.ssm_backend = "portable"
    model = build_model(cfg, initialize_motifs=False)
    model.load_state_dict(payload["model"], strict=True)


# ====================================== modality-conditional strand symmetry =====
def test_dna_only_rc_augmentation_preserves_rna_polarity():
    cfg = load_config("tiny")
    cfg.data.augmentation.reverse_complement_prob = 1.0
    cfg.data.augmentation.dna_only_reverse_complement = True
    dna_rec = SequenceRecord("ACGTACGTACGTACGTACGT", modality="DNA", strand="+", record_id="d")
    rna_rec = SequenceRecord("ACGUACGUACGUACGUACGU", modality="RNA", strand="+", record_id="r")
    ds = HelixDataset(
        [dna_rec, rna_rec],
        cfg.data,
        training=True,
        seed=0,
        apply_masking=False,
        emit_positive=True,
    )
    dna_item, rna_item = ds[0], ds[1]
    assert dna_item["metadata"]["reverse_complement_augmented"] is True
    assert rna_item["metadata"]["reverse_complement_augmented"] is False
    # RNA positive view also never flips strand when dna_only_reverse_complement=True.
    rng = np.random.default_rng(0)
    _, rna_rced = make_positive_view(
        np.array([A_ID, C_ID, G_ID, U_ID]), cfg.data.augmentation, rng, rna=True
    )
    _, dna_rced = make_positive_view(
        np.array([A_ID, C_ID, G_ID, T_ID]), cfg.data.augmentation, rng, rna=False
    )
    assert rna_rced is False and dna_rced is True


def test_rc_symmetric_dna_only_mirrors_dna_and_keeps_rna_forward():
    ids, mask, modality, strand = _mixed_batch()
    view = reverse_complement_view(ids, mask, modality, strand, flip_special_strand=True)

    cfg_dna = load_config("tiny")
    cfg_dna.model.tokenizer.rc_symmetric_router = True
    cfg_dna.model.tokenizer.rc_symmetric_dna_only = True
    cfg_dna.model.tokenizer.use_rar = True
    seed_everything(0)
    model_dna = HelixModel(cfg_dna.model).eval()

    cfg_plain = deepcopy(cfg_dna)
    cfg_plain.model.tokenizer.rc_symmetric_router = False
    cfg_plain.model.tokenizer.rc_symmetric_dna_only = False
    model_plain = HelixModel(cfg_plain.model).eval()
    model_plain.load_state_dict(model_dna.state_dict())

    with torch.no_grad():
        out_x = model_dna(ids, mask, modality, strand).tokenizer
        out_rc = model_dna(view.input_ids, mask, view.modality, view.strand).tokenizer
        out_plain = model_plain(ids, mask, modality, strand).tokenizer

    # DNA rows (0, 2): exact mirrored segmentation under RC(x).
    for row in (0, 2):
        valid = int(mask[row].sum())
        partner = view.edge_partner[row, :valid]
        has = partner >= 0
        assert torch.equal(out_x.boundaries[row, :valid][has], out_rc.boundaries[row][partner[has]])
        assert int(out_x.n_segments[row]) == int(out_rc.n_segments[row])

    # RNA rows (1, 3): bitwise identical to forward-only routing.
    for row in (1, 3):
        assert torch.equal(out_x.boundary_prob[row], out_plain.boundary_prob[row])
        assert torch.equal(out_x.boundaries[row], out_plain.boundaries[row])


def test_rc_consistency_loss_dna_only_ignores_rna_rows():
    z = torch.randn(4, 16, requires_grad=True)
    z_rc = torch.randn(4, 16)
    dna_mask = torch.tensor([True, False, True, False])
    loss = rc_consistency_loss(z, z_rc, mask=dna_mask)
    loss.backward()
    assert z.grad is not None
    assert z.grad[0].abs().sum() > 0 and z.grad[2].abs().sum() > 0
    assert z.grad[1].abs().sum() == 0 and z.grad[3].abs().sum() == 0
    # All-RNA batch returns zero cleanly without NaN.
    zero = rc_consistency_loss(z.detach(), z_rc, mask=torch.zeros(4, dtype=torch.bool))
    assert float(zero) == 0.0 and torch.isfinite(zero)


def test_dual_strand_dna_pwm_is_rc_equivariant_on_dna_and_directional_on_rna():
    cfg_fwd = MotifModuleConfig(n_filters=8, filter_width=7, dual_strand_dna=False)
    cfg_dual = MotifModuleConfig(n_filters=8, filter_width=7, dual_strand_dna=True)
    seed_everything(0)
    mod_fwd = MotifModule(cfg_fwd, hidden_size=16, presence_dim=8).eval()
    mod_dual = MotifModule(cfg_dual, hidden_size=16, presence_dim=8).eval()
    mod_dual.load_state_dict(mod_fwd.state_dict())  # zero extra parameters

    ids, mask, modality, strand = _mixed_batch(seed=2)
    view = reverse_complement_view(ids, mask, modality, strand, flip_special_strand=True)
    helper = HelixModel(load_config("tiny").model)
    oh_x = helper.one_hot_acgt(ids)
    oh_rc = helper.one_hot_acgt(view.input_ids)

    with torch.no_grad():
        s_dual_x = mod_dual.score(oh_x, modality)
        s_dual_rc = mod_dual.score(oh_rc, view.modality)
        s_fwd_x = mod_fwd.score(oh_x, modality)

    # DNA rows (0, 2): exact RC equivariance on the base region.
    for row in (0, 2):
        region = torch.nonzero(view.region[row]).flatten()
        mirror = view.index[row, region]
        assert torch.allclose(s_dual_x[row, region], s_dual_rc[row, mirror], atol=1e-5)

    # RNA rows (1, 3): identical to forward-only scoring.
    for row in (1, 3):
        assert torch.allclose(s_dual_x[row], s_fwd_x[row], atol=1e-6)


# ===================== bidirectional EMA, intra-segment pos, local refiner =====
def test_intra_segment_offsets_are_exact_and_swap_under_rc():
    b_hard = torch.tensor([
        [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    mask = torch.tensor([
        [True, True, True, True, True, True, False, False],
        [True, True, True, True, False, False, False, False],
    ])
    d_left, d_right = compute_intra_segment_offsets(b_hard, mask, max_pos=8)
    # Row 0 segments: [0,1], [2,3,4], [5]; padded [6,7] -> 0
    assert d_left[0].tolist() == [0, 1, 0, 1, 2, 0, 0, 0]
    assert d_right[0].tolist() == [1, 0, 2, 1, 0, 0, 0, 0]
    # Row 1 segments: [0], [1,2,3]; padded [4..7] -> 0
    assert d_left[1].tolist() == [0, 0, 1, 2, 0, 0, 0, 0]
    assert d_right[1].tolist() == [0, 2, 1, 0, 0, 0, 0, 0]


def test_bidirectional_ema_is_rc_symmetric_and_differentiable():
    torch.manual_seed(0)
    tok = DynamicChunkTokenizer(
        TokenizerConfig(bidirectional_upsample=True), hidden_size=8
    )
    # One DNA sequence [CLS] + 10 bases + [SEP] + 4 pads (V=12, L=16).
    valid = 12
    length = 16
    mask = torch.zeros(1, length, dtype=torch.bool)
    mask[0, :valid] = True
    # Mirrored boundary probs: p_rc[V - t] == p[t] for 1 <= t <= V - 1; p[0] = 1.
    p = torch.zeros(1, length)
    p[0, 0] = 1.0
    half = torch.tensor([0.9, 0.2, 0.7, 0.15, 0.8, 0.3])
    p[0, 1:7] = half
    p[0, 7:12] = half[:-1].flip(0)
    # Mirrored segments: 4 segments of sizes (3, 3, 3, 3) -> symmetric under reversal.
    seg_index = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]])
    seg_x = torch.randn(1, 4, 8, requires_grad=True)
    seg_rc = seg_x.detach().flip(1).clone().requires_grad_(True)
    seg_index_rc = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]])

    y_x = tok.upsample(seg_x, p, seg_index, mask)
    y_rc = tok.upsample(seg_rc, p, seg_index_rc, mask)
    assert torch.allclose(y_x[0, :valid], y_rc[0, :valid].flip(0), atol=1e-5)
    assert torch.count_nonzero(y_x[0, valid:]) == 0
    y_x.pow(2).sum().backward()
    assert seg_x.grad is not None and torch.isfinite(seg_x.grad).all()


def test_intra_segment_pos_breaks_order_and_masked_span_symmetry():
    cfg = load_config("tiny")
    cfg.model.tokenizer.mode = "fixed_chunk"
    cfg.model.tokenizer.target_compression = 4.0
    cfg.model.tokenizer.intra_segment_pos = True
    cfg.model.local_reconstruction_skip = False
    seed_everything(0)
    model = HelixModel(cfg.model).eval()

    # All-masked span inside one 4-base chunk gets distinct decoder states per position.
    ids = torch.tensor([[CLS_ID, MASK_ID, MASK_ID, MASK_ID, MASK_ID, SEP_ID, PAD_ID, PAD_ID]])
    mask = ids.ne(PAD_ID)
    with torch.no_grad():
        out = model(ids, mask)
    assert not torch.allclose(out.hidden[0, 1], out.hidden[0, 2], atol=1e-5)
    assert not torch.allclose(out.hidden[0, 2], out.hidden[0, 3], atol=1e-5)


def test_local_refiner_is_padding_invariant_and_trains():
    cfg = load_config("tiny")
    cfg.model.local_refiner_layers = 1
    cfg.model.local_refiner_kernel = 7
    cfg.model.tokenizer.bidirectional_upsample = True
    cfg.model.tokenizer.intra_segment_pos = True
    seed_everything(0)
    model = HelixModel(cfg.model).eval()

    g = torch.Generator().manual_seed(0)
    short = torch.randint(4, 8, (30,), generator=g)
    long = torch.randint(4, 8, (60,), generator=g)

    def wrap(bases: torch.Tensor, width: int) -> torch.Tensor:
        out = torch.full((width,), PAD_ID, dtype=torch.long)
        out[0] = CLS_ID
        out[1 : 1 + bases.numel()] = bases
        out[1 + bases.numel()] = SEP_ID
        return out

    alone = wrap(short, 36).unsqueeze(0)
    padded = torch.stack([wrap(short, 68), wrap(long, 68)])
    with torch.no_grad():
        out_alone = model(alone, alone.ne(PAD_ID))
        out_padded = model(padded, padded.ne(PAD_ID))
    n = short.numel() + 2
    assert torch.allclose(out_alone.hidden[0, :n], out_padded.hidden[0, :n], atol=1e-5)
    assert torch.count_nonzero(out_padded.hidden[0, n:]) == 0

    # Parameter summary matches and gradients flow through local_refiner and local_skip.
    summary = model.parameter_summary()
    assert summary["local_refiner"] > 0
    assert summary["total"] == sum(v for k, v in summary.items() if k not in ("total", "trainable"))
    model.train()
    out = model(padded, padded.ne(PAD_ID))
    out.mlm_logits.sum().backward()
    assert model.local_refiner is not None
    assert model.local_refiner.fuse_gate.weight.grad.abs().sum() > 0
    assert model.local_skip.weight.grad.abs().sum() > 0


# ================================ max+mean PWM FiLM & fp16-safe backbone =====
def test_max_mean_film_is_identity_at_init_and_sensitive_to_peak_motif():
    cfg = MotifModuleConfig(
        n_filters=8,
        filter_width=7,
        use_cross_attention=False,
        segment_context_mode="max_mean_film",
        dual_strand_dna=True,
    )
    module = MotifModule(cfg, hidden_size=16, presence_dim=8)
    seg = torch.randn(2, 3, 16)
    acts = torch.zeros(2, 12, 8)
    acts[:, 2, 0] = 5.0  # single sharp peak in segment 0
    seg_index = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]] * 2)
    mask = torch.ones(2, 12, dtype=torch.bool)
    # Zero-initialised FiLM projection acts as exact identity at step 0.
    assert torch.allclose(module.apply_segment_context(seg, acts, seg_index, mask), seg, atol=1e-6)
    with torch.no_grad():
        module.film_proj.weight.normal_(std=0.1)
    modulated = module.apply_segment_context(seg, acts, seg_index, mask)
    assert not torch.allclose(modulated[:, 0], seg[:, 0], atol=1e-4)
    assert torch.allclose(modulated[:, 1], seg[:, 1], atol=1e-6)  # no motif in segment 1


def test_rmsnorm_qk_norm_and_layerscale_exempt_from_weight_decay():
    cfg = load_config("tiny")
    cfg.model.backbone = BackboneConfig(
        hidden_size=32,
        n_blocks=4,
        attn_every=2,
        attn_num_heads=4,
        norm_type="rmsnorm",
        qk_norm=True,
        layer_scale_init=0.1,
    )
    cfg.model.embedding.hidden_size = 32
    cfg.model.tokenizer.intra_segment_pos = True
    cfg.model.local_refiner_layers = 1
    model = HelixModel(cfg.model)
    decay, no_decay = split_weight_decay(model)
    decay_names = {n for n, _ in decay}
    no_decay_names = {n for n, _ in no_decay}
    for name in no_decay_names:
        assert name not in decay_names
    assert any("q_norm" in n for n in no_decay_names)
    assert any("k_norm" in n for n in no_decay_names)
    assert any(n.endswith(".ls1") for n in no_decay_names)
    assert any("up_pos_left" in n for n in no_decay_names)
    assert not any("q_norm" in n or n.endswith(".ls1") or "norm" in n for n in decay_names)


# ================================ Wave 1 ablations & g4_v2_medium profile =====
@pytest.mark.parametrize("condition", EXPERIMENT_MATRIX["v2_wave1"] + ["v2_full_attn_nosigreg"])
def test_v2_wave1_conditions_build_and_step(condition, batch):
    base = load_config("tiny")
    cfg = make_ablation_config(base, condition)
    model = HelixModel(cfg.model)
    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    jepa_target = None
    if cfg.loss.lambda_jepa > 0:
        clean = torch.where(batch["labels"].ne(-100), batch["labels"], batch["input_ids"])
        jepa_target = model.latent_targets(
            clean, batch["attention_mask"], batch["modality"], batch["strand"]
        )
    lo = compute_composite_loss(
        out,
        batch,
        cfg.loss,
        target_compression=cfg.model.tokenizer.target_compression,
        step=1,
        jepa_target=jepa_target,
    )
    assert torch.isfinite(lo.total)
    lo.total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    summary = model.parameter_summary()
    assert summary["total"] == sum(v for k, v in summary.items() if k not in ("total", "trainable"))


def test_g4_v2_medium_profile_loads_and_validates():
    cfg = load_config("g4_v2_medium")
    assert cfg.profile == "g4_v2_medium"
    assert cfg.model.backbone.hidden_size == 512
    assert cfg.model.backbone.n_blocks == 12
    assert cfg.model.backbone.norm_type == "rmsnorm"
    assert cfg.model.backbone.qk_norm is True
    assert cfg.model.tokenizer.rc_symmetric_dna_only is True
    assert cfg.model.tokenizer.bidirectional_upsample is True
    assert cfg.model.tokenizer.intra_segment_pos is True
    assert cfg.model.motif_module.dual_strand_dna is True
    assert cfg.model.motif_module.segment_context_mode == "max_mean_film"
    assert cfg.model.motif_module.use_cross_attention is False
    assert cfg.model.local_refiner_layers == 1
    assert cfg.loss.lambda_nce == 0.0 and cfg.loss.lambda_rc == 0.0 and cfg.loss.lambda_sigreg > 0.0
    cfg.model.backbone.ssm_backend = "portable"
    model = build_model(cfg, initialize_motifs=False)
    n_params = model.num_parameters()
    assert 40_000_000 < n_params < 65_000_000


def test_v2_config_validation_rejects_bad_values():
    for mut in (
        lambda c: setattr(c.model.backbone, "norm_type", "batchnorm"),
        lambda c: setattr(c.model.backbone, "layer_scale_init", -0.1),
        lambda c: setattr(c.model.tokenizer, "max_intra_segment_pos", 0),
        lambda c: setattr(c.model.motif_module, "segment_context_mode", "max_only"),
        lambda c: setattr(c.model, "local_refiner_layers", -1),
        lambda c: setattr(c.model, "local_refiner_kernel", 6),
    ):
        cfg = load_config("tiny")
        mut(cfg)
        with pytest.raises(ValueError):
            _validate_config(cfg)
