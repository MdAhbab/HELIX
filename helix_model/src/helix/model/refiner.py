"""Base-resolution gated U-Net refiner for post-upsample local-global fusion.

After the dynamic-chunking hourglass upsamples backbone segment states back to base
resolution, fine-grained tasks (splice donor/acceptor dinucleotides, narrow TF motifs)
need nonlinear interaction between base-level local features ``h0`` and global context
``hidden``. This module replaces a bare scalar-gated linear skip with:

1. position- and channel-wise gated fusion of ``hidden`` and projected ``h0``,
2. ``n_layers`` lightweight depthwise-separable Conv1d + compact SwiGLU residual blocks
   at base resolution (``O(L)`` compute, padding-invariant, LayerScale-stabilised).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.model.norm import build_norm


class _CompactSwiGLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LocalRefinerBlock(nn.Module):
    """One O(L) depthwise-separable Conv + compact SwiGLU residual block."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        dropout: float = 0.1,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("local_refiner_kernel must be a positive odd integer")
        self.norm1 = build_norm(dim, norm_type, eps)
        self.dw_conv = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.pw_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = build_norm(dim, norm_type, eps)
        self.mlp = _CompactSwiGLU(dim)
        self.dropout = nn.Dropout(dropout)
        scale = float(layer_scale_init) if layer_scale_init > 0 else 0.1
        self.ls1 = nn.Parameter(torch.full((dim,), scale))
        self.ls2 = nn.Parameter(torch.full((dim,), scale))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        # Zero padding before depthwise conv so right-padding never leaks into valid bases.
        h = self.norm1(x) * m
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw_proj(F.gelu(h))
        x = (x + self.dropout(h * self.ls1)) * m
        f = self.mlp(self.norm2(x))
        return (x + self.dropout(f * self.ls2)) * m


class LocalRefiner(nn.Module):
    """Gated local-global skip fusion followed by ``n_layers`` refinement blocks."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        kernel_size: int = 7,
        norm_type: str = "layernorm",
        eps: float = 1e-5,
        dropout: float = 0.1,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        self.fuse_gate = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.fuse_gate.bias)
        self.fuse_norm = build_norm(dim, norm_type, eps)
        self.blocks = nn.ModuleList(
            [
                LocalRefinerBlock(
                    dim,
                    kernel_size=kernel_size,
                    norm_type=norm_type,
                    eps=eps,
                    dropout=dropout,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(
        self,
        hidden: torch.Tensor,
        local_feat: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(hidden.dtype)
        if local_feat is not None:
            gate = torch.sigmoid(self.fuse_gate(torch.cat([hidden, local_feat], dim=-1)))
            x = self.fuse_norm(hidden + gate * local_feat) * m
        else:
            x = self.fuse_norm(hidden) * m
        for block in self.blocks:
            x = block(x, mask)
        return x
