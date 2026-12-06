"""Interpretable motif-extraction module.

A bank of K convolutional filters parameterised as **log-odds position weight
matrices** so that each filter response over one-hot bases is exactly a PWM
log-likelihood score -- i.e. every filter *is* a motif detector whose weights export
directly to a PWM/PFM. The module provides:

* per-position motif activations (for attribution / seqlets),
* a multi-label motif-presence head,
* segment context and cross-attention driven by those activations and the same
  PWM bank. There is no second, unrelated motif memory.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import MotifModuleConfig
from helix.vocab import Modality


class MotifModule(nn.Module):
    def __init__(self, config: MotifModuleConfig, hidden_size: int, presence_dim: int):
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        k, w = config.n_filters, config.filter_width
        # Filter probabilities are a softmax over the 4 bases at each position;
        # the conv weight is the log-odds vs. background, so scores are PWM LLRs.
        self.filter_logits = nn.Parameter(torch.randn(k, w, 4) * 0.1)
        # init_trainable=False freezes the bank (the pwm_db_frozen ablation); the
        # per-filter thresholds stay trainable. Database priming happens after
        # construction (helix.model.motif_init, called from helix.build.build_model).
        self.filter_logits.requires_grad_(config.init_trainable)
        # Per-filter origin records (motif id, file, cluster, ...) once primed from a
        # database; stored in checkpoint metadata and named in the motif export.
        self.filter_sources: list[dict] | None = None
        self.threshold = nn.Parameter(torch.zeros(k))
        bg = torch.tensor(config.pwm_background, dtype=torch.float32).clamp_min(1e-6)
        self.register_buffer("log_background", bg.log(), persistent=True)

        self.presence = nn.Linear(k, presence_dim)
        # Segment context is either a legacy linear projection of mean activations or
        # a zero-initialised bounded FiLM layer driven by log1p(max) + log1p(mean).
        if config.segment_context_mode == "max_mean_film":
            self.activation_to_hidden: nn.Linear | None = None
            self.film_proj: nn.Linear | None = nn.Linear(2 * k, 2 * hidden_size)
            nn.init.zeros_(self.film_proj.weight)
            nn.init.zeros_(self.film_proj.bias)
        else:
            self.activation_to_hidden = nn.Linear(k, hidden_size, bias=False)
            self.film_proj = None
        self.activation_bias = nn.Parameter(torch.zeros(k))

        # Cross-attention reads the PWM bank, then gates it by activation strength.
        self.use_cross = config.use_cross_attention
        if self.use_cross:
            # Derive memory entries from the same PWM probabilities used for scoring.
            # This keeps the motif identity exposed to the backbone tied to the
            # interpretable filters instead of learning a second unrelated bank.
            self.pwm_memory_proj = nn.Linear(w * 4, hidden_size, bias=False)
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.n_heads = config.cross_attn_heads
            if hidden_size % self.n_heads != 0:
                raise ValueError("hidden_size must be divisible by cross_attn_heads")

    # ---- PWM machinery ----------------------------------------------------------
    def pwm_logodds(self) -> torch.Tensor:
        """Log-odds PWM weights ``M^(f)_{j,b} = log P^(f)_{j,b} - log q_b``, shape (K, w, 4)."""
        log_p = F.log_softmax(self.filter_logits, dim=-1)
        return log_p - self.log_background  # type: ignore[operator]

    def pwm_probabilities(self) -> torch.Tensor:
        """Position probability matrices ``P^(f)`` (K, w, 4) for export."""
        return F.softmax(self.filter_logits, dim=-1)

    def score(
        self,
        one_hot: torch.Tensor,
        modality: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """PWM log-likelihood scores per position: one_hot (B, L, 4) -> (B, L, K).

        When ``dual_strand_dna`` is enabled, DNA positions take ``max(s_fwd, s_rev)``
        using the reverse-complemented PWM kernel (A<->T, C<->G and reversed width,
        zero extra parameters), while single-stranded RNA positions stay forward-only.
        """
        length = one_hot.shape[1]
        weight = self.pwm_logodds().permute(0, 2, 1)  # (K, 4, w)
        x = one_hot.transpose(1, 2)  # (B, 4, L)
        pad = self.config.filter_width // 2
        s_fwd = F.conv1d(x, weight, padding=pad)[:, :, :length].transpose(1, 2)  # (B, L, K)
        if not self.config.dual_strand_dna:
            return s_fwd
        weight_rc = weight.flip(1, 2)  # complement (0<->3, 1<->2) + reverse along width
        s_rev = F.conv1d(x, weight_rc, padding=pad)[:, :, :length].transpose(1, 2)
        s_both = torch.maximum(s_fwd, s_rev)
        if modality is None:
            return s_both
        # Padding carries modality id 0 (== Modality.DNA), so exclude padded positions.
        if mask is not None:
            is_dna = modality.eq(Modality.DNA) & mask.bool()
        else:
            is_dna = modality.eq(Modality.DNA) & ~modality.eq(Modality.RNA).any(
                dim=1, keepdim=True
            )
        return torch.where(is_dna.unsqueeze(-1), s_both, s_fwd)

    def _activate(self, s: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        a = F.relu(s - self.threshold)  # (B, L, K)
        if mask is not None:
            a = a * mask.unsqueeze(-1).to(a.dtype)
        return a

    def activations(
        self,
        one_hot: torch.Tensor,
        mask: torch.Tensor | None = None,
        modality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Rectified, masked PWM activations only (the strand-symmetric router's RC pass)."""
        return self._activate(self.score(one_hot, modality, mask), mask)

    def forward(
        self,
        one_hot: torch.Tensor,
        mask: torch.Tensor | None = None,
        modality: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (activations a, raw scores s, presence_logits)."""
        s = self.score(one_hot, modality, mask)
        a = self._activate(s, mask)
        if mask is not None:
            m = mask.unsqueeze(-1).to(a.dtype)
            pooled = a.sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = a.mean(dim=1)
        presence_logits = self.presence(pooled)
        return a, s, presence_logits

    def _activation_summary(
        self, activations: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Masked mean PWM activation, shape ``(B, K)``."""
        if mask is None:
            return activations.mean(dim=1)
        weights = mask.to(activations.dtype).unsqueeze(-1)
        return (activations * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def _segment_stats(
        self,
        activations: torch.Tensor,
        seg_index: torch.Tensor,
        n_segments: int,
        mask: torch.Tensor | None = None,
        *,
        include_max: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Masked per-segment mean (and optional max) of non-negative PWM activations."""
        b_size, _, n_filters = activations.shape
        weights = (
            mask.to(activations.dtype)
            if mask is not None
            else torch.ones(
                activations.shape[:2], device=activations.device, dtype=activations.dtype
            )
        )
        weighted = activations * weights.unsqueeze(-1)
        index = seg_index.clamp(0, n_segments - 1).unsqueeze(-1).expand_as(weighted)
        pooled = activations.new_zeros(b_size, n_segments, n_filters)
        pooled.scatter_add_(1, index, weighted)
        denom = activations.new_zeros(b_size, n_segments)
        denom.scatter_add_(1, seg_index.clamp(0, n_segments - 1), weights)
        mean = pooled / denom.clamp_min(1e-6).unsqueeze(-1)
        if not include_max:
            return mean, None
        # ReLU activations are >= 0 and padded positions are 0, so zero-init amax is exact.
        seg_max = activations.new_zeros(b_size, n_segments, n_filters)
        seg_max.scatter_reduce_(1, index, weighted, reduce="amax", include_self=True)
        return mean, seg_max

    def segment_activation_context(
        self,
        activations: torch.Tensor,
        seg_index: torch.Tensor,
        n_segments: int,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool explicit PWM activations onto hard segments and project them.

        ``activations`` is ``(B, L, K)``, ``seg_index`` is ``(B, L)``, and the
        result is ``(B, M, H)``. Padded positions do not contribute.
        """
        b_size, _, n_filters = activations.shape
        if n_segments < 1 or n_filters != self.config.n_filters:
            return activations.new_zeros(b_size, max(n_segments, 1), self.hidden_size)
        if self.activation_to_hidden is None:
            raise RuntimeError(
                "segment_activation_context is only available when segment_context_mode='mean'; "
                "use apply_segment_context instead"
            )
        mean, _ = self._segment_stats(activations, seg_index, n_segments, mask)
        return self.activation_to_hidden(mean)

    def apply_segment_context(
        self,
        segments: torch.Tensor,
        activations: torch.Tensor,
        seg_index: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject per-segment PWM context into ``segments`` (additive mean or max+mean FiLM)."""
        n_segments = segments.shape[1]
        if n_segments < 1 or activations.shape[-1] != self.config.n_filters:
            return segments
        if self.film_proj is not None:
            mean, seg_max = self._segment_stats(
                activations, seg_index, n_segments, mask, include_max=True
            )
            assert seg_max is not None
            feat = torch.cat([torch.log1p(seg_max), torch.log1p(mean)], dim=-1)
            gamma, beta = self.film_proj(feat).chunk(2, dim=-1)
            return segments * (1.0 + torch.tanh(gamma)) + beta
        return segments + self.segment_activation_context(
            activations, seg_index, n_segments, mask
        )

    # ---- cross-attention into the backbone --------------------------------------
    def cross_attention(
        self,
        segments: torch.Tensor,
        activations: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Segment tokens attend to the PWM bank, gated by motif activations.

        The keys and values are projections of the same probability matrices used
        for scoring. When activations are provided, each filter's value is scaled
        by how strongly that filter fired on the sequence.
        """
        if not self.use_cross:
            return torch.zeros_like(segments)
        b, m, h = segments.shape
        dh = h // self.n_heads
        motif_memory = self.pwm_memory_proj(
            self.pwm_probabilities().reshape(self.config.n_filters, -1)
        )
        k_bank = motif_memory.shape[0]

        q = self.q_proj(segments).view(b, m, self.n_heads, dh).transpose(1, 2)
        k = self.k_proj(motif_memory).view(k_bank, self.n_heads, dh)
        v = self.v_proj(motif_memory).view(k_bank, self.n_heads, dh)
        k = k.permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)  # (B, H, K, dh)
        v = v.permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
        if activations is not None and activations.shape[-1] == k_bank:
            summary = self._activation_summary(activations, mask)
            gate = torch.sigmoid(self.activation_bias + summary)
            v = v * gate[:, None, :, None]

        out = F.scaled_dot_product_attention(q, k, v)  # (B, H, M, dh)
        out = out.transpose(1, 2).reshape(b, m, h)
        return self.o_proj(out)

    def consensus_strings(self) -> list[str]:
        """Argmax consensus (A/C/G/T) for each filter, for quick inspection/logging."""
        probs = self.pwm_probabilities()  # (K, w, 4)
        idx = probs.argmax(dim=-1)  # (K, w)
        bases = "ACGT"
        return ["".join(bases[i] for i in row) for row in idx.tolist()]

    @property
    def information_content(self) -> torch.Tensor:
        """Per-filter total information content (bits), a motif-quality summary."""
        probs = self.pwm_probabilities().clamp_min(1e-8)
        ic = (probs * (probs.log2() + math.log2(4))).sum(dim=-1)  # (K, w)
        return ic.sum(dim=-1)  # (K,)
