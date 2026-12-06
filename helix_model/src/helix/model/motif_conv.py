"""Multi-scale depthwise-separable 1D convolution front end.

Produces local features H^(0) that (a) seed the dynamic-chunking router and (b) give
the backbone motif-scale context. Kernel widths span typical motif lengths. Each
width uses a depthwise-separable convolution (depthwise spatial mixing + pointwise
channel mixing) for parameter efficiency; per-width features are ReLU'd, concatenated,
projected to the model width, and layer-normalised. A residual keeps the raw
embedding available.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import MotifConvConfig


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("motif conv kernel widths must be odd for 'same' padding")
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels
        )
        self.pointwise = nn.Conv1d(channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, L)
        return self.pointwise(self.depthwise(x))


class MotifConv(nn.Module):
    def __init__(self, config: MotifConvConfig, hidden_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        self.branches = nn.ModuleList(
            [
                DepthwiseSeparableConv1d(hidden_size, config.channels_per_width, w)
                for w in config.kernel_widths
            ]
        )
        concat_dim = config.channels_per_width * len(config.kernel_widths)
        self.project = nn.Linear(concat_dim, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.act = nn.ReLU() if config.activation == "relu" else nn.GELU()

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """x: (B, L, H) -> H^(0): (B, L, H). ``padding_mask`` (B, L) True == valid."""
        if padding_mask is not None:
            x = x * padding_mask.unsqueeze(-1).to(x.dtype)
        xt = x.transpose(1, 2)  # (B, H, L)
        feats = [self.act(branch(xt)) for branch in self.branches]
        cat = torch.cat(feats, dim=1).transpose(1, 2)  # (B, L, concat_dim)
        h0 = self.norm(x + self.dropout(self.project(cat)))
        if padding_mask is not None:
            h0 = h0 * padding_mask.unsqueeze(-1).to(h0.dtype)
        return h0


def local_base_entropy(
    one_hot: torch.Tensor, window: int = 17, min_valid: int | None = None
) -> torch.Tensor:
    """Sliding-window Shannon entropy (bits) of base composition, for Region-Aware Ratio.

    ``one_hot`` is ``(B, L, 4)``. Returns ``(B, L)`` entropy in bits, where low values
    mark low-complexity/repetitive regions (compress harder) and high values mark
    information-dense regions (keep more tokens).

    Only valid A/C/G/T/U positions are counted. N, ``[MASK]``, padding and the special
    tokens are all-zero rows of ``one_hot`` and are left out of both the counts and the
    window size, so they can no longer look maximally information-dense. A window
    with fewer than ``min_valid`` valid bases (default: half the window, rounded up)
    returns NaN, which the tokenizer treats as neutral (base threshold). The window is
    centred: ``window`` must be odd and covers ``window // 2`` bases on each side.

    The result is bitwise strand-symmetric: counts are rounded to the integers they
    are, and the four channel terms are summed as ``(A + T) + (C + G)``, an order that
    complementation (A <-> T, C <-> G) leaves unchanged. The reverse complement then
    has exactly the same entropy at the mirror position, which the strand-symmetric
    router needs.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("local_base_entropy needs an odd window so it is centred")
    if min_valid is None:
        min_valid = (window + 1) // 2
    x = one_hot.float().transpose(1, 2)  # (B, 4, L)
    kernel = torch.ones(4, 1, window, device=one_hot.device, dtype=x.dtype)
    counts = F.conv1d(x, kernel, padding=window // 2, groups=4).round()  # (B, 4, L)
    total = counts.sum(dim=1)  # (B, L) valid bases in each window (exact integers)
    probs = counts / total.clamp_min(1.0).unsqueeze(1)
    terms = probs * probs.clamp_min(1e-12).log2()  # 0 log 0 = 0
    entropy = -((terms[:, 0] + terms[:, 3]) + (terms[:, 1] + terms[:, 2]))
    return entropy.masked_fill(total < min_valid, float("nan"))
