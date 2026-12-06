"""Full-model forward/backward shapes and the composite objective wiring."""

from __future__ import annotations

import torch

from helix.config.schema import BackboneConfig
from helix.losses.composite import compute_composite_loss
from helix.model.attention import MultiHeadSelfAttention


def test_forward_shapes(model, batch):
    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"], grl_lambda=0.5)
    b, length = batch["input_ids"].shape
    vocab = model.config.embedding.vocab_size
    assert out.mlm_logits.shape == (b, length, vocab)
    assert out.hidden.shape == (b, length, model.config.backbone.hidden_size)
    assert out.embedding.shape[0] == b
    assert out.domain_logits.shape == (b, model.config.heads.n_domains)
    assert out.motif_activations.shape[:2] == (b, length)
    assert out.struct_logits.shape == (b, length, 3)


def test_backward_produces_finite_grads(model, batch, tiny_config):
    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    _, z_pos = model.embed_sequence(
        batch["pos_input_ids"], batch["pos_attention_mask"], batch["pos_modality"], batch["pos_strand"]
    )
    lo = compute_composite_loss(
        out, batch, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression, z_pos=z_pos,
    )
    assert torch.isfinite(lo.total)
    lo.total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_parameter_summary_consistent(model):
    s = model.parameter_summary()
    assert s["total"] == sum(v for k, v in s.items() if k not in ("total", "trainable"))
    assert s["trainable"] <= s["total"]


def test_one_hot_matches_bases(model):
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])  # A C G T U N
    oh = model.one_hot_acgt(ids)
    assert oh.shape == (1, 6, 4)
    assert oh[0, 3, 3] == 1.0 and oh[0, 4, 3] == 1.0  # T, U -> channel 3
    assert oh[0, 5].sum() == 0.0  # N -> zeros


def test_local_attention_matches_full_when_window_covers_sequence():
    full_cfg = BackboneConfig(
        hidden_size=16, attn_num_heads=2, attn_window=0, dropout=0.0
    )
    local_cfg = BackboneConfig(
        hidden_size=16, attn_num_heads=2, attn_window=8, dropout=0.0
    )
    full = MultiHeadSelfAttention(full_cfg).eval()
    local = MultiHeadSelfAttention(local_cfg).eval()
    local.load_state_dict(full.state_dict())
    x = torch.randn(2, 6, 16)
    mask = torch.ones(2, 6, dtype=torch.bool)
    assert torch.allclose(full(x, mask), local(x, mask), atol=1e-5, rtol=1e-5)


def test_local_skip_changes_base_resolution_and_receives_gradients(model, batch):
    model.eval()
    args = (
        batch["input_ids"],
        batch["attention_mask"],
        batch["modality"],
        batch["strand"],
    )
    before = model(*args).hidden.detach()
    assert model.local_skip is not None
    with torch.no_grad():
        model.local_skip_gate.fill_(-30.0)
    after = model(*args).hidden.detach()
    assert not torch.allclose(before, after, atol=1e-5)

    model.train()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.local_skip_gate.fill_(0.0)
    out = model(*args)
    out.mlm_logits.sum().backward()
    assert model.local_skip.weight.grad is not None
    assert model.local_skip.weight.grad.abs().sum() > 0


def test_motif_routing_changes_boundary_probabilities(tiny_config, batch):
    from copy import deepcopy

    from helix.model import HelixModel

    routed = deepcopy(tiny_config.model)
    routed.motif_module.condition_routing = True
    plain = deepcopy(routed)
    plain.motif_module.condition_routing = False
    with_routing = HelixModel(routed)
    without_routing = HelixModel(plain)
    with torch.no_grad():
        with_routing.motif_module.threshold.fill_(-5.0)
    without_routing.load_state_dict(with_routing.state_dict())
    with_routing.eval()
    without_routing.eval()
    args = (
        batch["input_ids"],
        batch["attention_mask"],
        batch["modality"],
        batch["strand"],
    )
    routed_prob = with_routing(*args).tokenizer.boundary_prob
    plain_prob = without_routing(*args).tokenizer.boundary_prob
    assert not torch.allclose(routed_prob, plain_prob, atol=1e-5)


def test_pwm_activations_drive_segment_context(model):
    module = model.motif_module
    batch, length = 2, 12
    filters = module.config.n_filters
    activations = torch.zeros(batch, length, filters)
    activations[:, :, 0] = 1.0
    zeros = torch.zeros_like(activations)
    seg_index = torch.zeros(batch, length, dtype=torch.long)
    seg_index[:, length // 2 :] = 1
    mask = torch.ones(batch, length, dtype=torch.bool)
    hidden = model.config.backbone.hidden_size

    context = module.segment_activation_context(activations, seg_index, 2, mask)
    silent = module.segment_activation_context(zeros, seg_index, 2, mask)
    assert context.shape == (batch, 2, hidden)
    assert not torch.allclose(context, silent)

    segments = torch.randn(batch, 3, hidden)
    attended = module.cross_attention(segments, activations, mask)
    unattended = module.cross_attention(segments, zeros, mask)
    assert attended.shape == segments.shape
    assert not torch.allclose(attended, unattended)


def test_local_attention_bounds_query_workspace(monkeypatch):
    real_sdpa = torch.nn.functional.scaled_dot_product_attention
    seen_shapes = []

    def tracked_sdpa(q, k, v, *args, **kwargs):
        seen_shapes.append((q.shape[-2], k.shape[-2]))
        return real_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", tracked_sdpa
    )
    attention = MultiHeadSelfAttention(
        BackboneConfig(
            hidden_size=16,
            attn_num_heads=2,
            attn_window=4,
            attn_query_chunk_size=3,
            dropout=0.0,
        )
    ).eval()
    x = torch.randn(2, 17, 16)
    mask = torch.ones(2, 17, dtype=torch.bool)
    mask[0, -3:] = False
    out = attention(x, mask)

    assert out.shape == x.shape
    assert len(seen_shapes) > 1
    assert max(query_length for query_length, _ in seen_shapes) <= 3
    assert max(key_length for _, key_length in seen_shapes) <= 11
    assert torch.count_nonzero(out[0, -3:]) == 0


def test_outputs_do_not_depend_on_batch_padding(model):
    """A sequence must embed identically alone and next to a longer partner."""
    from helix.vocab import CLS_ID, PAD_ID, SEP_ID

    generator = torch.Generator().manual_seed(0)
    short = torch.randint(4, 8, (40,), generator=generator)
    long = torch.randint(4, 8, (90,), generator=generator)

    def wrap(bases: torch.Tensor, width: int) -> torch.Tensor:
        ids = torch.full((width,), PAD_ID, dtype=torch.long)
        ids[0] = CLS_ID
        ids[1 : 1 + bases.numel()] = bases
        ids[1 + bases.numel()] = SEP_ID
        return ids

    model.eval()
    alone = wrap(short, 48).unsqueeze(0)
    padded = torch.stack([wrap(short, 96), wrap(long, 96)])
    with torch.no_grad():
        out_alone = model(alone, alone.ne(PAD_ID))
        out_padded = model(padded, padded.ne(PAD_ID))
    n = short.numel() + 2
    assert torch.allclose(out_alone.pooled[0], out_padded.pooled[0], atol=1e-5)
    assert torch.allclose(out_alone.hidden[0, :n], out_padded.hidden[0, :n], atol=1e-5)


def test_explicit_mamba_backend_never_falls_back_silently():
    import pytest

    from helix.model.ssm import BiMamba
    from helix.utils.env import has_mamba_ssm

    if has_mamba_ssm() and torch.cuda.is_available():
        pytest.skip("fused mamba-ssm kernels are available on this machine")
    config = BackboneConfig(hidden_size=16, ssm_backend="mamba")
    with pytest.raises(RuntimeError, match="ssm_backend=mamba"):
        BiMamba(config)
    assert BiMamba(BackboneConfig(hidden_size=16, ssm_backend="auto")) is not None
