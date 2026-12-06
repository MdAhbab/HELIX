"""Hybrid bidirectional backbone: interleaved BiMamba + periodic local attention.

A pre-norm stack where every ``attn_every``-th
block is a compact local or full attention layer (RoPE and SDPA) and the rest are
bidirectional state-space (BiMamba) blocks. Each block uses SwiGLU MLPs and residual
connections. Operating on the compressed segment sequence keeps attention affordable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from helix.config.schema import BackboneConfig
from helix.model.attention import MultiHeadSelfAttention
from helix.model.norm import build_norm
from helix.model.ssm import BiMamba, SelectiveSSM


class SwiGLU(nn.Module):
    """Gated SiLU MLP (Shazeer 2020): down(silu(gate(x)) * up(x))."""

    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inner, bias=False)
        self.up_proj = nn.Linear(dim, inner, bias=False)
        self.down_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class HelixBlock(nn.Module):
    def __init__(self, config: BackboneConfig, use_attention: bool):
        super().__init__()
        d = config.hidden_size
        self.use_attention = use_attention
        self.norm1 = build_norm(d, config.norm_type, config.norm_eps)
        self.mixer: nn.Module = (
            MultiHeadSelfAttention(config) if use_attention else BiMamba(config)
        )
        self.norm2 = build_norm(d, config.norm_type, config.norm_eps)
        inner = _round_multiple(int(config.mlp_ratio * d), 8)
        self.mlp = SwiGLU(d, inner)
        self.dropout = nn.Dropout(config.dropout)
        if config.layer_scale_init > 0.0:
            self.ls1: nn.Parameter | None = nn.Parameter(
                torch.full((d,), float(config.layer_scale_init))
            )
            self.ls2: nn.Parameter | None = nn.Parameter(
                torch.full((d,), float(config.layer_scale_init))
            )
        else:
            self.ls1 = None
            self.ls2 = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        mixed = self.mixer(self.norm1(x), mask)
        if self.ls1 is not None:
            mixed = mixed * self.ls1
        x = x + self.dropout(mixed)
        ff = self.mlp(self.norm2(x))
        if self.ls2 is not None:
            ff = ff * self.ls2
        x = x + self.dropout(ff)
        return x


class HybridBackbone(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.config = config
        blocks = []
        self.block_types: list[str] = []
        for i in range(config.n_blocks):
            use_attn = ((i + 1) % config.attn_every) == 0 if config.attn_every > 0 else False
            blocks.append(HelixBlock(config, use_attn))
            self.block_types.append("attn" if use_attn else "ssm")
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = build_norm(config.hidden_size, config.norm_type, config.norm_eps)
        self.use_checkpoint = False

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Checkpoint whole blocks, or (off) let the portable scan bound its own memory.

        Checkpointed blocks are recomputed in the backward pass anyway, so the portable
        scan's own recomputation (:class:`helix.model.ssm.SelectiveSSM`) is switched off
        under checkpointing and on without it.
        """
        self.use_checkpoint = enabled
        for module in self.modules():
            if isinstance(module, SelectiveSSM):
                module.memory_bounded = not enabled

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, mask, use_reentrant=False)
            else:
                x = block(x, mask)
        return self.norm_out(x)

    @property
    def n_attention_blocks(self) -> int:
        return sum(t == "attn" for t in self.block_types)


def _round_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m
