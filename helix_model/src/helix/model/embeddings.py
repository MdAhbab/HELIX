"""Input representation: base + modality + strand (+ optional aligned tracks).

Each token embedding is the sum of a learned base
embedding, a learned modality embedding (DNA/RNA), and a learned strand embedding.
RoPE is applied later, inside attention, on the compressed segment sequence. Optional
aligned auxiliary tracks (conservation, accessibility, probing reactivity, ...) are
projected and added when provided.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from helix.config.schema import EmbeddingConfig


class HelixEmbedding(nn.Module):
    def __init__(self, config: EmbeddingConfig):
        super().__init__()
        self.config = config
        h = config.hidden_size
        self.token = nn.Embedding(config.vocab_size, h, padding_idx=config.padding_idx)
        self.modality = (
            nn.Embedding(config.modality_size, h) if config.use_modality else None
        )
        self.strand = nn.Embedding(config.strand_size, h) if config.use_strand else None
        self.aux_proj = (
            nn.Linear(config.aux_track_dim, h) if config.aux_track_dim > 0 else None
        )
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        input_ids: torch.Tensor,  # (B, L)
        modality: torch.Tensor | None = None,  # (B, L)
        strand: torch.Tensor | None = None,  # (B, L)
        aux_tracks: torch.Tensor | None = None,  # (B, L, aux_track_dim)
    ) -> torch.Tensor:
        x = self.token(input_ids)
        if self.modality is not None and modality is not None:
            x = x + self.modality(modality)
        if self.strand is not None and strand is not None:
            x = x + self.strand(strand)
        if self.aux_proj is not None and aux_tracks is not None:
            x = x + self.aux_proj(aux_tracks)
        return self.dropout(self.norm(x))
