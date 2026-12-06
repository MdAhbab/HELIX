"""Output heads and pooling for HELIX.

All heads are optional and configured via :class:`HeadsConfig`. Reconstruction /
token-level heads read the up-sampled base-resolution states; sequence-level heads
read a pooled representation. The domain classifier is fed through the gradient
reversal layer so its gradient *removes* domain nuisance from the encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import HeadsConfig
from helix.model.grl import grad_reverse


def pool_hidden(
    hidden: torch.Tensor, mask: torch.Tensor | None, mode: str = "mean"
) -> torch.Tensor:
    """Pool ``(B, L, H)`` to ``(B, H)`` respecting the padding mask."""
    if mode == "cls":
        return hidden[:, 0]
    if mask is None:
        if mode == "max":
            return hidden.max(dim=1).values
        return hidden.mean(dim=1)
    m = mask.unsqueeze(-1).to(hidden.dtype)
    if mode == "max":
        neg = torch.finfo(hidden.dtype).min
        return hidden.masked_fill(~mask.unsqueeze(-1), neg).max(dim=1).values
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


class MLMHead(nn.Module):
    def __init__(self, hidden: int, vocab: int, dropout: float):
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(hidden, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(F.gelu(self.dense(x)))
        return self.decoder(self.dropout(x))


class ProjectionHead(nn.Module):
    """Contrastive projection g(.): pooled hidden -> L2-normalised embedding z.

    ``project`` returns the raw projector output. InfoNCE, SupCon, and RC
    consistency use the normalised ``forward`` output; VICReg uses the raw output,
    as in Bardes et al. (2022), because unit vectors cannot reach its unit-std target.
    """

    def __init__(self, hidden: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, proj_dim),
        )

    def project(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.project(pooled), dim=-1)


class DomainClassifier(nn.Module):
    def __init__(self, hidden: int, n_domains: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_domains)
        )

    def forward(self, pooled: torch.Tensor, grl_lambda: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(pooled, grl_lambda))


class TokenClassificationHead(nn.Module):
    def __init__(self, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dropout(x))


class SequenceClassificationHead(nn.Module):
    def __init__(self, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, n_classes)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dropout(pooled))


class RegressionHead(nn.Module):
    def __init__(self, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dropout(pooled))


class RNAStructureHead(nn.Module):
    """Lightweight per-position secondary-structure head (unpaired / paired-i / paired-j).

    A full L x L pairing map is optional and expensive; this 3-class token head gives a
    trainable structure-aware auxiliary consistent with ``SequenceRecord.structure``.
    """

    def __init__(self, hidden: int, n_states: int = 3):
        super().__init__()
        self.proj = nn.Linear(hidden, n_states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class LatentPredictor(nn.Module):
    """Predictor of the latent-prediction term: context state -> clean-input state."""

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HelixHeads(nn.Module):
    """Container assembling the enabled heads from :class:`HeadsConfig`."""

    def __init__(self, config: HeadsConfig, hidden: int, vocab: int):
        super().__init__()
        self.config = config
        self.mlm = MLMHead(hidden, vocab, config.dropout) if config.mlm else None
        self.ar = MLMHead(hidden, vocab, config.dropout) if config.autoregressive else None
        self.projection = (
            ProjectionHead(hidden, config.projection_dim) if config.projection else None
        )
        self.domain = (
            DomainClassifier(hidden, config.n_domains) if config.domain_classifier else None
        )
        self.rna_structure = RNAStructureHead(hidden) if config.rna_structure else None
        self.seq_cls = (
            SequenceClassificationHead(hidden, config.n_classes, config.dropout)
            if config.sequence_classification
            else None
        )
        self.token_cls = (
            TokenClassificationHead(hidden, config.n_token_classes, config.dropout)
            if config.token_classification
            else None
        )
        self.regression = (
            RegressionHead(hidden, config.regression_dim, config.dropout)
            if config.regression
            else None
        )
        # Built last so the profiles without them keep their parameter initialisation.
        self.latent_predictor = LatentPredictor(hidden) if config.latent_predictor else None
        self.region = (
            TokenClassificationHead(hidden, config.region_classes, config.dropout)
            if config.region_classes > 0
            else None
        )
