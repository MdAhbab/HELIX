"""Dynamic-chunking tokenizer: hard routing, diagnostics, and base expansion."""

from __future__ import annotations

import torch

from helix.config.schema import TokenizerConfig
from helix.model.tokenizer import DynamicChunkTokenizer


def _inputs(b=2, length=32, h=16):
    torch.manual_seed(0)
    h_feats = torch.randn(b, length, h, requires_grad=True)
    mask = torch.ones(b, length, dtype=torch.bool)
    mask[0, 24:] = False  # some padding in the first sequence
    return h_feats, mask


def test_boundary_prob_in_range_and_first_is_boundary():
    tok = DynamicChunkTokenizer(TokenizerConfig(), hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    assert torch.all(out.boundary_prob >= 0) and torch.all(out.boundary_prob <= 1)
    assert torch.all(out.boundaries[:, 0] == 1.0)  # first valid position always a boundary
    # Padded positions never open a segment.
    assert out.boundaries[0, 24:].sum() == 0


def test_router_gradients_flow():
    tok = DynamicChunkTokenizer(TokenizerConfig(), hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    loss = out.segments.pow(2).mean()
    loss.backward()
    assert tok.w_q.weight.grad is not None
    assert tok.w_q.weight.grad.abs().sum() > 0


def test_boundary_gate_is_hard_forward_and_soft_backward():
    tok = DynamicChunkTokenizer(
        TokenizerConfig(straight_through=True), hidden_size=16
    )
    h, mask = _inputs()
    out = tok(h, mask)
    assert torch.allclose(out.boundary_gate.detach(), out.boundaries, atol=1e-6)
    out.boundary_gate.sum().backward()
    assert tok.w_q.weight.grad is not None
    assert tok.w_q.weight.grad.abs().sum() > 0


def test_single_base_mode_no_compression():
    tok = DynamicChunkTokenizer(TokenizerConfig(mode="single_base"), hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    # Every valid position is its own segment -> compression ~= 1.
    assert torch.allclose(out.compression_ratio, torch.tensor(1.0), atol=1e-5)


def test_fixed_chunk_mode_hits_target():
    cfg = TokenizerConfig(mode="fixed_chunk", target_compression=4.0)
    tok = DynamicChunkTokenizer(cfg, hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    # Uniform boundaries every 4 -> compression close to 4.
    assert 3.0 <= float(out.compression_ratio) <= 5.0


def test_dynamic_mode_respects_max_compression_safety_ceiling():
    cfg = TokenizerConfig(boundary_threshold=0.99, max_compression=8.0)
    tok = DynamicChunkTokenizer(cfg, hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    assert float(out.compression_ratio) <= 8.0
    assert out.forced_boundary_count.sum() > 0
    expected_rate = out.n_segments.float() / mask.sum(dim=1)
    assert torch.allclose(out.boundary_rate, expected_rate)
    assert torch.all((out.mean_boundary_probability >= 0) & (out.mean_boundary_probability <= 1))
    assert torch.isfinite(out.boundary_entropy).all()


def test_upsample_restores_length():
    tok = DynamicChunkTokenizer(TokenizerConfig(), hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    seg_repr = out.segments  # (B, M, h)
    up = tok.upsample(seg_repr, out.boundary_prob, out.seg_index, mask)
    assert up.shape == h.shape  # base resolution restored exactly


def test_segment_mask_matches_counts():
    tok = DynamicChunkTokenizer(TokenizerConfig(), hidden_size=16)
    h, mask = _inputs()
    out = tok(h, mask)
    assert torch.all(out.segment_mask.sum(dim=1) == out.n_segments)


def test_forward_keeps_hard_segment_indices():
    tok = DynamicChunkTokenizer(
        TokenizerConfig(boundary_threshold=0.99, max_compression=8.0, straight_through=True),
        hidden_size=16,
    )
    h, mask = _inputs()
    out = tok(h, mask)
    expected = (out.boundaries.cumsum(dim=1) - 1).clamp_min(0).long()
    assert torch.equal(out.seg_index, expected)
    assert set(out.boundaries.unique().tolist()) <= {0.0, 1.0}
    assert torch.allclose(out.boundary_gate.detach(), out.boundaries, atol=1e-6)
    valid = mask.sum(dim=1).float()
    assert torch.all(valid / out.n_segments.float() <= 8.0 + 1e-4)
