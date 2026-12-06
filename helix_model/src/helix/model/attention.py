"""Periodic compact local or full self-attention over compressed segment tokens.

Because the tokenizer already reduced the sequence by ``rho``, attention runs on
``M = L/rho`` tokens, so even full attention is affordable. Uses PyTorch
``scaled_dot_product_attention`` (which dispatches to a fused/flash kernel on CUDA)
with RoPE applied to q/k. The sliding-window path processes bounded query chunks
against their local key spans. It never materializes a sequence-wide ``T x T`` mask
or duplicates every key/value vector for every query.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import BackboneConfig
from helix.model.norm import RMSNorm
from helix.model.rope import RotaryEmbedding, apply_rotary


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: BackboneConfig):
        super().__init__()
        d = config.hidden_size
        if d % config.attn_num_heads != 0:
            raise ValueError(
                f"hidden_size {d} not divisible by attn_num_heads {config.attn_num_heads}"
            )
        self.n_heads = config.attn_num_heads
        self.head_dim = d // self.n_heads
        self.window = config.attn_window
        self.query_chunk_size = max(1, config.attn_query_chunk_size)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.rope = RotaryEmbedding(self.head_dim, theta=config.rope_theta)
        self.dropout_p = config.dropout

    def _build_mask(
        self, mask: torch.Tensor | None, seq_len: int, device: torch.device
    ) -> torch.Tensor | None:
        """Build a key-padding mask for full attention.

        Returns a ``(B, 1, T, T)`` bool mask (True == attend) for SDPA, or ``None`` when
        padding does not constrain attention. Local attention uses a compact windowed
        path and never constructs this dense matrix.
        """
        if mask is None:
            return None

        key_keep = mask[:, None, None, :]  # (B,1,1,T) True==valid key
        combined = key_keep.expand(-1, 1, seq_len, -1)
        # Guard against fully-masked query rows (all-pad): allow self so softmax is finite.
        eye = torch.eye(seq_len, dtype=torch.bool, device=device)[None, None]
        combined = combined | eye
        return combined

    def _local_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Sliding-window SDPA with bounded workspace and no full ``T x T`` mask.

        When one query chunk's key span (``query_chunk_size + 2 * window``) already
        covers the whole sequence, chunking saves no workspace, so a single SDPA call
        with the dense band mask runs instead. It applies exactly the same band, key
        padding and all-masked-row fallback, so the outputs are the same; only the
        number of kernel launches changes (one instead of ``T / query_chunk_size``).
        """
        _, _, seq_len, _ = q.shape
        radius = min(self.window, max(0, seq_len - 1))
        if radius == 0:
            out = v
            if mask is not None:
                out = out * mask[:, None, :, None].to(out.dtype)
            return out
        dropout_p = self.dropout_p if self.training else 0.0
        if seq_len <= self.query_chunk_size + 2 * radius:
            positions = torch.arange(seq_len, device=q.device)
            band = (positions[:, None] - positions[None, :]).abs() <= radius
            attn_mask = band[None, None]
            if mask is not None:
                attn_mask = attn_mask & mask[:, None, None, :]
                # Same fallback as the chunked path: an all-masked (padded) query row
                # gets its own key so the softmax stays finite; it is zeroed below.
                safe = ~attn_mask.any(dim=-1, keepdim=True)
                eye = torch.eye(seq_len, dtype=torch.bool, device=q.device)
                attn_mask = attn_mask | (safe & eye)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
            )
            if mask is not None:
                out = out * mask[:, None, :, None].to(out.dtype)
            return out

        chunks = []
        for query_start in range(0, seq_len, self.query_chunk_size):
            query_stop = min(seq_len, query_start + self.query_chunk_size)
            key_start = max(0, query_start - radius)
            key_stop = min(seq_len, query_stop + radius)

            query_positions = torch.arange(
                query_start, query_stop, device=q.device
            )
            key_positions = torch.arange(key_start, key_stop, device=q.device)
            local_keep = (
                (query_positions[:, None] - key_positions[None, :]).abs() <= radius
            )
            attn_mask = local_keep[None, None]
            if mask is not None:
                attn_mask = attn_mask & mask[:, None, None, key_start:key_stop]
                # Invalid padded queries are zeroed after SDPA. Give an all-masked row
                # one harmless self key so every backend has a finite softmax input.
                # Applied unconditionally (a no-op for rows with keys): no host sync.
                safe = ~attn_mask.any(dim=-1, keepdim=True)
                fallback = F.one_hot(
                    query_positions - key_start,
                    num_classes=key_stop - key_start,
                ).bool()[None, None]
                attn_mask = attn_mask | (safe & fallback)

            chunks.append(
                F.scaled_dot_product_attention(
                    q[:, :, query_start:query_stop],
                    k[:, :, key_start:key_stop],
                    v[:, :, key_start:key_stop],
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                )
            )

        out = torch.cat(chunks, dim=2)
        if mask is not None:
            out = out * mask[:, None, :, None].to(out.dtype)
        return out

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_size, seq_len, d = x.shape
        qkv = self.qkv(x).view(b_size, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, Dh)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q, k = apply_rotary(q, k, cos, sin)

        if self.window > 0:
            out = self._local_attention(q, k, v, mask)
        else:
            attn_mask = self._build_mask(mask, seq_len, x.device)
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(b_size, seq_len, d)
        return self.proj(out)
