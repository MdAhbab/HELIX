"""Differentiable dynamic-chunking tokenizer (H-Net).

This is the "waist" of the hourglass. From the motif-conv features it:

1. **routes boundaries** from the cosine dissimilarity of adjacent projected features,
2. **down-samples** each segment to one token via confidence-weighted mean pooling,
3. exposes boundary statistics for the **ratio-control** loss (target rho ~= 6), with
   an optional entropy-conditioned **Region-Aware Ratio** threshold,
4. **expands** the backbone's per-segment output back to base resolution with
   boundary-guided smoothing. The top-level model adds a pre-compression local
   residual because expansion by itself is not invertible.

Segment assignment is discrete (integer ``seg_index``); gradients reach the router
through the confidence pooling weights, the up-sampling coefficients, and the ratio
loss, exactly as in H-Net. STE / Gumbel relaxations are provided for the hard
boundary decision when stronger exploration is wanted.

Two inference-time and symmetry extensions sit on top of the router:

* **Compression knob.** :attr:`DynamicChunkTokenizer.threshold_override` replaces the
  boundary threshold, and :attr:`DynamicChunkTokenizer.target_ratio_override` picks a
  per-sequence threshold so that ``M ~= L_valid / r``. Neither touches the weights;
  the region-aware rule and the collapse guard still apply (see
  :mod:`helix.eval.compression`).
* **Strand-symmetric router.** Given a :class:`RouterMirror` (the route features of the
  reverse complement and the edge mirror map of :mod:`helix.model.rc`), each edge's
  probability is averaged with its mirrored edge, the region-aware threshold is read
  per edge, and the collapse guard breaks ties symmetrically. The hard segmentation
  of ``RC(x)`` is then exactly the mirror of that of ``x``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import TokenizerConfig

_EPS = 1e-6
_SCAN_CHUNK = 64  # positions per chunk of the parallel up-sampling scan
# Upper clamp on p in log(1 - p), so the smoothing scan never takes log(0).
_KEEP_FLOOR = 1e-6


@dataclass
class TokenizerOutput:
    segments: torch.Tensor  # (B, M, H) down-sampled segment representations
    segment_mask: torch.Tensor  # (B, M) bool, True where a real segment exists
    boundary_prob: torch.Tensor  # (B, L) p_t
    boundaries: torch.Tensor  # (B, L) hard 0/1 boundary indicators
    boundary_gate: torch.Tensor  # (B, L) hard forward values with STE gradients
    seg_index: torch.Tensor  # (B, L) long, 0-based segment id per base position
    input_mask: torch.Tensor  # (B, L) bool
    compression_ratio: torch.Tensor  # scalar, mean L_valid / M over the batch
    n_segments: torch.Tensor  # (B,) long
    boundary_rate: torch.Tensor  # (B,) hard boundary fraction over valid positions
    mean_boundary_probability: torch.Tensor  # (B,) mean soft router probability
    boundary_entropy: torch.Tensor  # (B,) mean Bernoulli entropy in nats
    forced_boundary_count: torch.Tensor  # (B,) boundaries added by collapse guard
    # (B,) share of valid positions whose threshold the region-aware rule moved.
    rar_adjusted_fraction: torch.Tensor | None = None
    # (B,) base threshold used: the configured or overridden value, or the
    # per-sequence quantile in target-ratio mode (a margin p_t - RAR offset).
    effective_threshold: torch.Tensor | None = None
    # Optional (B, L) intra-segment offsets (distance to segment start / end).
    intra_left: torch.Tensor | None = None
    intra_right: torch.Tensor | None = None


@dataclass
class RouterMirror:
    """Reverse-complement routing inputs for the strand-symmetric router."""

    features: torch.Tensor  # (B, L, H) route features of RC(x), in RC(x)'s layout
    partner: torch.Tensor  # (B, L) long: mirrored edge of RC(x) for each edge, -1 if none
    # Optional (B,) bool mask restricting RC symmetrisation to selected rows (e.g. DNA only).
    apply_mask: torch.Tensor | None = None


def _valid_prefix_reversal_index(mask: torch.Tensor, length: int) -> torch.Tensor:
    """``(B, L)`` gather index reversing each row's valid prefix (padding stays at end)."""
    lengths = mask.sum(dim=1, keepdim=True)
    positions = torch.arange(length, device=mask.device).unsqueeze(0)
    return torch.where(positions < lengths, lengths - 1 - positions, positions)


def compute_intra_segment_offsets(
    b_hard: torch.Tensor, mask: torch.Tensor, max_pos: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorised ``(d_left, d_right)`` distance from each base to its segment start/end."""
    b_size, length = b_hard.shape
    pos = torch.arange(length, device=b_hard.device).unsqueeze(0).expand(b_size, -1)
    is_start = b_hard.bool() & mask
    seg_start = torch.where(is_start, pos, torch.zeros_like(pos)).cummax(dim=1).values
    d_left = (pos - seg_start).clamp(0, max_pos - 1)

    next_start = torch.cat([is_start[:, 1:], torch.ones_like(is_start[:, :1])], dim=1)
    next_invalid = torch.cat([~mask[:, 1:], torch.ones_like(mask[:, :1])], dim=1)
    is_end = mask & (next_start | next_invalid)
    neg_pos = torch.where(is_end, -pos, torch.full_like(pos, -length))
    seg_end = -neg_pos.flip(1).cummax(dim=1).values.flip(1)
    d_right = (seg_end - pos).clamp(0, max_pos - 1)

    zero = torch.zeros_like(d_left)
    return torch.where(mask, d_left, zero), torch.where(mask, d_right, zero)


@dataclass
class RouteResult:
    p: torch.Tensor  # (B, L) boundary probabilities (symmetrised with a mirror)
    b_hard: torch.Tensor
    b_gate: torch.Tensor
    seg_index: torch.Tensor
    forced_boundary_count: torch.Tensor  # (B,) added by the collapse guard
    rar_adjusted_fraction: torch.Tensor  # (B,)
    effective_threshold: torch.Tensor  # (B,)


def _gumbel_sigmoid(logits: torch.Tensor, tau: float) -> torch.Tensor:
    u1 = torch.rand_like(logits).clamp_(_EPS, 1 - _EPS)
    u2 = torch.rand_like(logits).clamp_(_EPS, 1 - _EPS)
    noise = torch.log(u1) - torch.log(u2)  # Logistic(0,1) = difference of Gumbels
    return torch.sigmoid((logits + noise) / tau)


def ema_scan(log_keep: torch.Tensor, drive: torch.Tensor, chunk: int = _SCAN_CHUNK) -> torch.Tensor:
    """Solve ``s_t = exp(log_keep_t) * s_{t-1} + drive_t`` (``s_{-1} = 0``) exactly.

    ``log_keep`` is ``(B, L)`` with values ``<= 0`` and ``drive`` is ``(B, L, H)``. The
    decay is one scalar per position shared by all ``H`` features, so a chunked
    log-space scan is a pair of masked matmuls:

    1. inside each chunk of ``chunk`` positions, ``s_t = sum_{s<=t} exp(S_t - S_s)
       drive_s`` with ``S`` the within-chunk cumulative ``log_keep``;
    2. chunk-end states are carried across chunks with the same masked form over the
       chunk totals, and injected as ``exp(S_t) * carry``.

    Every exponent is a difference ``S_t - S_s`` with ``s <= t``, hence ``<= 0``; the
    upper triangle is masked to ``-inf`` before exponentiating, so nothing overflows.
    """
    b_size, length, hid = drive.shape
    if length == 0:
        return drive
    width = max(1, min(chunk, length))
    n_chunks = -(-length // width)
    pad = n_chunks * width - length
    if pad:
        # keep = 1 and drive = 0 leave the state unchanged; the tail is dropped below.
        log_keep = F.pad(log_keep, (0, pad))
        drive = F.pad(drive, (0, 0, 0, pad))
    cum = log_keep.reshape(b_size, n_chunks, width).cumsum(dim=-1)  # (B, c, T), <= 0
    tril = torch.ones(width, width, dtype=torch.bool, device=drive.device).tril()
    neg_inf = torch.tensor(float("-inf"), device=drive.device, dtype=cum.dtype)
    weights = torch.where(tril, cum.unsqueeze(-1) - cum.unsqueeze(-2), neg_inf).exp()
    states = weights @ drive.reshape(b_size, n_chunks, width, hid)  # (B, c, T, H)
    if n_chunks > 1:
        totals = cum[..., -1].cumsum(dim=-1)  # (B, c) cumulative chunk log decays
        tril_c = torch.ones(n_chunks, n_chunks, dtype=torch.bool, device=drive.device).tril()
        carry_w = torch.where(
            tril_c, totals.unsqueeze(-1) - totals.unsqueeze(-2), neg_inf
        ).exp()
        carry = carry_w @ states[:, :, -1]  # (B, c, H): state at the end of each chunk
        carry_in = torch.cat([carry.new_zeros(b_size, 1, hid), carry[:, :-1]], dim=1)
        states = states + cum.exp().unsqueeze(-1) * carry_in.unsqueeze(2)
    return states.reshape(b_size, n_chunks * width, hid)[:, :length]


def _ema_log_keep(p: torch.Tensor) -> torch.Tensor:
    """``log(1 - p_t)`` for ``t >= 1`` and 0 at ``t = 0`` (``z_0 = x_0`` from a zero state)."""
    log_keep = torch.log1p(-p[:, 1:].clamp(max=1.0 - _KEEP_FLOOR))
    return torch.cat([log_keep.new_zeros(p.shape[0], 1), log_keep], dim=1)


class _BoundaryEMA(torch.autograd.Function):
    """``z_0 = x_0``, ``z_t = p_t x_t + (1 - p_t) z_{t-1}``, with an exact adjoint.

    Both passes are :func:`ema_scan`. The backward pass solves the adjoint recurrence
    ``lam_t = g_t + (1 - p_{t+1}) lam_{t+1}`` as a reverse scan and then forms
    ``dL/dx_t = p_t lam_t`` (``lam_0`` at ``t = 0``) and
    ``dL/dp_t = sum_h lam_t (x_t - z_{t-1})``. Differentiating through ``log(1 - p)``
    instead would multiply float32 round-off by ``1 / (1 - p)``, up to 1e4 at the
    router's probability clamp. Only ``p``, ``x`` and ``z`` are saved for backward.
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        drive = torch.cat([x[:, :1], p[:, 1:, None] * x[:, 1:]], dim=1)
        z = ema_scan(_ema_log_keep(p), drive)
        ctx.save_for_backward(p, x, z)
        return z

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        p, x, z = ctx.saved_tensors
        log_keep = _ema_log_keep(p)
        # Reversed time: position tau carries the decay (1 - p) of original t = L - tau.
        reverse_log = torch.cat([log_keep[:, :1], log_keep[:, 1:].flip(1)], dim=1)
        lam = ema_scan(reverse_log, grad.flip(1)).flip(1)
        grad_x = torch.cat([lam[:, :1], p[:, 1:, None] * lam[:, 1:]], dim=1)
        grad_p = torch.cat(
            [p.new_zeros(p.shape[0], 1), (lam[:, 1:] * (x[:, 1:] - z[:, :-1])).sum(-1)], dim=1
        )
        return grad_p, grad_x


def ema_reference(p: torch.Tensor, broadcast: torch.Tensor) -> torch.Tensor:
    """The original per-base smoothing loop, kept as the reference for :func:`ema_scan`."""
    p_ = p.unsqueeze(-1)
    outputs = [broadcast[:, 0]]
    prev = broadcast[:, 0]
    for t in range(1, broadcast.shape[1]):
        prev = p_[:, t] * broadcast[:, t] + (1.0 - p_[:, t]) * prev
        outputs.append(prev)
    return torch.stack(outputs, dim=1)


class DynamicChunkTokenizer(nn.Module):
    def __init__(self, config: TokenizerConfig, hidden_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size
        d = config.route_dim or hidden_size
        self.w_q = nn.Linear(hidden_size, d, bias=False)
        self.w_k = nn.Linear(hidden_size, d, bias=False)
        if config.intra_segment_pos:
            self.down_pos_left: nn.Embedding | None = nn.Embedding(
                config.max_intra_segment_pos, hidden_size
            )
            self.down_pos_right: nn.Embedding | None = nn.Embedding(
                config.max_intra_segment_pos, hidden_size
            )
            nn.init.normal_(self.down_pos_left.weight, std=0.02)
            nn.init.normal_(self.down_pos_right.weight, std=0.02)
        else:
            self.down_pos_left = None
            self.down_pos_right = None
        # Inference-time compression knob (helix.eval.compression.compression_knob).
        # Plain attributes, not parameters or buffers: the trained weights and the
        # state_dict are untouched. Only the dynamic, non-Gumbel decision reads them.
        self.threshold_override: float | None = None
        self.target_ratio_override: float | None = None

    # ---- boundary router --------------------------------------------------------
    def boundary_probability(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``p_t = (1 - cos(W_q h_t, W_k h_{t-1})) / 2`` with ``p_0 = 1`` and 0 on padding."""
        b_size = h.shape[0]
        q = F.normalize(self.w_q(h), dim=-1)
        k = F.normalize(self.w_k(h), dim=-1)
        cos = (q[:, 1:] * k[:, :-1]).sum(-1)  # (B, L-1) sim(q_t, k_{t-1})
        p = 0.5 * (1.0 - cos)  # dissimilarity in [0, 1]
        ones = torch.ones(b_size, 1, device=h.device, dtype=p.dtype)
        p = torch.cat([ones, p], dim=1)  # p_0 = 1 (first token always a boundary)
        p = p.clamp(self.config.min_boundary_prob, 1.0 - self.config.min_boundary_prob)
        # Padded positions never open a segment.
        return torch.where(mask, p, torch.zeros_like(p))

    @staticmethod
    def symmetrize(
        p: torch.Tensor,  # (B, L) router output on x
        p_mirror: torch.Tensor,  # (B, L) router output on RC(x)
        partner: torch.Tensor,  # (B, L) mirrored edge on RC(x), -1 if none
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``p_sym[t] = (p[t] + p_mirror[partner[t]]) / 2`` and the forced-edge mask.

        An edge without a partner mirrors the start of the row or the end after its
        last valid position, both of which are always boundaries, so it is forced to
        ``p = 1`` like ``p_0``. Position 0 is always forced. Float addition commutes,
        so routing ``RC(x)`` gives bitwise the same values at the mirrored edges.
        """
        has_partner = partner >= 0
        mirrored = p_mirror.gather(1, partner.clamp_min(0))
        p_sym = torch.where(has_partner, 0.5 * (p + mirrored), torch.ones_like(p))
        forced = mask & ~has_partner
        forced[:, 0] = mask[:, 0]
        p_sym = torch.where(forced, torch.ones_like(p_sym), p_sym)
        return torch.where(mask, p_sym, torch.zeros_like(p_sym)), forced

    @staticmethod
    def edge_entropy(local_entropy: torch.Tensor) -> torch.Tensor:
        """Base entropy of edge ``t``: the mean over its flanking positions ``t-1, t``.

        The per-position entropy of ``RC(x)`` at the mirror position equals that of
        ``x``, but edge ``t`` mirrors to an edge whose right-hand position is the mirror
        of ``t - 1``. Reading the entropy per edge makes the region-aware threshold
        strand-symmetric. A NaN flank (too few valid bases) keeps the edge neutral.
        """
        left = F.pad(local_entropy[:, :-1], (1, 0), value=float("nan"))
        return 0.5 * (left + local_entropy)

    def route(
        self,
        h: torch.Tensor,  # (B, L, H)
        mask: torch.Tensor,  # (B, L) bool
        local_entropy: torch.Tensor | None = None,  # (B, L) for RAR
        mirror: RouterMirror | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return probabilities, hard/STE gates, hard indices, and guard counts."""
        r = self.route_full(h, mask, local_entropy, mirror)
        return r.p, r.b_hard, r.b_gate, r.seg_index, r.forced_boundary_count

    def route_full(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        local_entropy: torch.Tensor | None = None,
        mirror: RouterMirror | None = None,
    ) -> RouteResult:
        """:meth:`route` plus the region-aware and threshold diagnostics."""
        b_size, length, _ = h.shape
        forced_boundary_count = torch.zeros(
            b_size, dtype=torch.long, device=h.device
        )
        symmetric = mirror is not None and self.config.mode == "dynamic"
        p = self.boundary_probability(h, mask)
        forced = torch.zeros_like(mask)
        forced[:, 0] = mask[:, 0]
        if mirror is not None and symmetric:
            p_sym, forced_sym = self.symmetrize(
                p, self.boundary_probability(mirror.features, mask), mirror.partner, mask
            )
            if mirror.apply_mask is None:
                p, forced = p_sym, forced_sym
                if local_entropy is not None:
                    local_entropy = self.edge_entropy(local_entropy)
            else:
                use_sym = mirror.apply_mask[:, None]
                p = torch.where(use_sym, p_sym, p)
                forced = torch.where(use_sym, forced_sym, forced)
                if local_entropy is not None:
                    local_entropy = torch.where(
                        use_sym, self.edge_entropy(local_entropy), local_entropy
                    )
        # Diagnostics in float32 (exact counts under fp16 autocast).
        valid_count = mask.sum(dim=1).clamp_min(1).float()
        rar_fraction = torch.zeros(b_size, device=h.device)
        effective = torch.full((b_size,), self._base_threshold(), device=h.device)

        if self.config.mode == "single_base":
            # Ablation: every position is a boundary (M = L, no compression).
            b_hard = torch.ones_like(p)
            b_gate = b_hard
        elif self.config.mode == "fixed_chunk":
            # Ablation: uniform boundaries every round(target_compression) positions.
            stride = max(1, round(self.config.target_compression))
            pos = torch.arange(p.shape[1], device=p.device)
            b_hard = (pos % stride == 0).float().unsqueeze(0).expand_as(p).clone()
            b_gate = b_hard
        else:
            offset = self._rar_offset(local_entropy, p)
            if offset is not None:
                rar_fraction = ((offset != 0) & mask).sum(dim=1).float() / valid_count
            if self.config.use_gumbel and self.training:
                logits = torch.logit(p.clamp(_EPS, 1 - _EPS))
                soft = _gumbel_sigmoid(logits, self.config.gumbel_tau)
                b_hard = (soft >= 0.5).float()
                b_gate = b_hard + soft - soft.detach()
            else:
                if self.target_ratio_override is not None:
                    b_hard, tau = self._ratio_boundaries(
                        p, offset, mask, forced, float(self.target_ratio_override)
                    )
                    effective = tau.float().clamp(-1.0, 2.0)
                else:
                    b_hard = (p >= self._threshold_from_offset(offset)).float()
                b_gate = b_hard + p - p.detach() if self.config.straight_through else b_hard
        b_hard = b_hard * mask.to(b_hard.dtype)
        b_gate = b_gate * mask.to(b_gate.dtype)
        # Force the first valid position of each sequence to be a boundary.
        b_hard[:, 0] = mask[:, 0].to(b_hard.dtype)
        b_gate[:, 0] = mask[:, 0].to(b_gate.dtype)
        if symmetric:
            # Edges whose mirror is a row end (p_sym = 1, constant).
            b_hard = torch.where(forced, torch.ones_like(b_hard), b_hard)
            b_gate = torch.where(forced, torch.ones_like(b_gate), b_gate)
        if self.config.mode == "dynamic" and self.config.max_compression > 0:
            # Collapse guard, batched with no host syncs: in every row, add the
            # highest-probability non-boundary positions until L_valid / M is at most
            # max_compression. Ties go to the earlier position; with a mirror they go
            # to the edge nearer the mirror centre, and a tied mirror pair is added
            # together (possibly one boundary more than needed) so the guard commutes
            # with reverse complementation.
            valid_length = mask.sum(dim=1)  # (B,)
            minimum_segments = torch.ceil(
                valid_length.float() / self.config.max_compression
            ).clamp_min(1)
            missing = (minimum_segments - b_hard.sum(dim=1).float()).clamp_min(0)
            candidates = mask & b_hard.eq(0)
            candidates[:, 0] = False
            scores = torch.where(candidates, p, torch.full_like(p, float("-inf")))
            if mirror is not None and symmetric:
                rank_sym = self._symmetric_rank(scores, mirror.partner)
                if mirror.apply_mask is None:
                    rank = rank_sym
                else:
                    order = torch.sort(scores, dim=1, descending=True, stable=True).indices
                    rank_plain = torch.empty_like(order).scatter_(
                        1, order, torch.arange(length, device=p.device).expand(b_size, -1)
                    )
                    rank = torch.where(mirror.apply_mask[:, None], rank_sym, rank_plain)
            else:
                order = torch.sort(scores, dim=1, descending=True, stable=True).indices
                rank = torch.empty_like(order).scatter_(
                    1, order, torch.arange(length, device=p.device).expand(b_size, -1)
                )
            chosen = candidates & (rank < missing.unsqueeze(1))
            forced_boundary_count = chosen.sum(dim=1)
            b_hard = torch.where(chosen, torch.ones_like(b_hard), b_hard)
            if self.config.straight_through:
                b_gate = torch.where(chosen, 1.0 + p - p.detach(), b_gate)
            else:
                b_gate = torch.where(chosen, torch.ones_like(b_gate), b_gate)

        seg_index = (torch.cumsum(b_hard, dim=1) - 1.0).clamp_min(0).long()
        return RouteResult(
            p=p,
            b_hard=b_hard,
            b_gate=b_gate,
            seg_index=seg_index,
            forced_boundary_count=forced_boundary_count,
            rar_adjusted_fraction=rar_fraction,
            effective_threshold=effective,
        )

    @staticmethod
    def _symmetric_rank(scores: torch.Tensor, partner: torch.Tensor) -> torch.Tensor:
        """Guard rank by score (descending), then distance to the mirror centre.

        ``|t - partner_t| = |2t - (s + e)|`` is the same for an edge and for its mirror
        on ``RC(x)``, so the order of the (score, distance) keys is strand-invariant.
        The only keys that can still tie are an edge and its in-row mirror image; such
        a pair shares the rank of its first member, so both or neither are added.
        """
        length = scores.shape[1]
        positions = torch.arange(length, device=scores.device).expand_as(partner)
        distance = torch.where(
            partner >= 0, (positions - partner).abs(), torch.full_like(partner, 2 * length)
        )
        by_distance = torch.sort(distance, dim=1, stable=True).indices
        by_score = torch.sort(
            scores.gather(1, by_distance), dim=1, descending=True, stable=True
        ).indices
        order = by_distance.gather(1, by_score)
        sorted_scores = scores.gather(1, order)
        sorted_distance = distance.gather(1, order)
        tied = (sorted_scores[:, 1:] == sorted_scores[:, :-1]) & (
            sorted_distance[:, 1:] == sorted_distance[:, :-1]
        )
        new_group = torch.cat([torch.ones_like(tied[:, :1]), ~tied], dim=1)
        slots = positions.expand_as(order)
        group_start = torch.where(new_group, slots, torch.zeros_like(slots)).cummax(dim=1).values
        return torch.empty_like(order).scatter_(1, order, group_start)

    def _ratio_boundaries(
        self,
        p: torch.Tensor,
        offset: torch.Tensor | None,
        mask: torch.Tensor,
        forced: torch.Tensor,
        ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Target-ratio mode: a per-sequence threshold so that ``M ~= L_valid / ratio``.

        Edges are ranked by the margin ``p_t - offset_t`` (the region-aware offset, 0
        without RAR), so the rule keeps its regional shape and only the base threshold
        moves. ``tau_b`` is the k-th largest margin over non-forced valid edges, with
        ``k = round(L_valid / ratio) - n_forced``; every edge with margin >= tau_b opens
        a segment, so ties add segments instead of being broken by position.
        """
        length = p.shape[1]
        margin = p if offset is None else p - offset
        candidates = mask & ~forced
        # Counts in float32: under fp16 autocast, integers above 2048 are not exact.
        target = (mask.sum(dim=1).float() / ratio).round().clamp_min(1.0)
        wanted = (target - forced.sum(dim=1).float()).clamp_min(0.0)
        scores = torch.where(candidates, margin, torch.full_like(margin, float("-inf")))
        ranked = torch.sort(scores, dim=1, descending=True).values
        kth = ranked.gather(1, (wanted.long() - 1).clamp(0, length - 1).unsqueeze(1)).squeeze(1)
        tau = torch.where(wanted >= 1, kth, torch.full_like(kth, float("inf")))
        b_hard = (candidates & (margin >= tau.unsqueeze(1))) | forced
        return b_hard.to(p.dtype), tau

    def _base_threshold(self) -> float:
        if self.threshold_override is not None:
            return float(self.threshold_override)
        return self.config.boundary_threshold

    def _rar_offset(
        self, local_entropy: torch.Tensor | None, like: torch.Tensor
    ) -> torch.Tensor | None:
        """Region-aware offsets: +delta where entropy is low, -delta where high, else 0."""
        if not self.config.use_rar or local_entropy is None:
            return None
        d = self.config.rar_threshold_delta
        # NaN marks windows with too few valid bases (N, [MASK], padding): neutral.
        known = ~torch.isnan(local_entropy)
        low = known & (local_entropy < self.config.rar_entropy_low)
        high = known & (local_entropy > self.config.rar_entropy_high)
        offset = torch.zeros_like(like)
        offset = torch.where(low, offset + d, offset)
        return torch.where(high, offset - d, offset)

    def _threshold_from_offset(self, offset: torch.Tensor | None):
        base = self._base_threshold()
        if offset is None:
            return base
        return (base + offset).clamp(0.05, 0.95)

    def _threshold(self, p: torch.Tensor, local_entropy: torch.Tensor | None):
        return self._threshold_from_offset(self._rar_offset(local_entropy, p))

    # ---- down-sample ------------------------------------------------------------
    def downsample(
        self,
        h: torch.Tensor,  # (B, L, H)
        p: torch.Tensor,  # (B, L)
        b_hard: torch.Tensor,  # (B, L)
        seg_index: torch.Tensor,  # (B, L)
        mask: torch.Tensor,  # (B, L)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Confidence-weighted mean pooling: S_j = sum_t c_t h_t / sum_t c_t."""
        b_size, length, hid = h.shape
        n_seg = b_hard.sum(dim=1).long().clamp_min(1)  # (B,)
        m_max = int(n_seg.max().item())

        conf = torch.maximum(p, 1.0 - p) * mask.to(p.dtype)  # (B, L)
        weighted = h * conf.unsqueeze(-1)  # (B, L, H)

        idx = seg_index.unsqueeze(-1).expand(-1, -1, hid)  # (B, L, H)
        num = h.new_zeros(b_size, m_max, hid).scatter_add_(1, idx, weighted)
        den = p.new_zeros(b_size, m_max).scatter_add_(1, seg_index, conf)
        segments = num / den.clamp_min(_EPS).unsqueeze(-1)

        seg_ar = torch.arange(m_max, device=h.device)[None, :]
        seg_mask = seg_ar < n_seg[:, None]
        segments = segments * seg_mask.unsqueeze(-1).to(segments.dtype)
        return segments, seg_mask, n_seg

    # ---- up-sample --------------------------------------------------------------
    def upsample(
        self,
        seg_repr: torch.Tensor,  # (B, M, H) backbone output at segment resolution
        p: torch.Tensor,  # (B, L)
        seg_index: torch.Tensor,  # (B, L)
        mask: torch.Tensor,  # (B, L)
    ) -> torch.Tensor:
        """Boundary-guided expansion back to base resolution ``(B, L, H)``.

        Smoothing is the per-base EMA ``z_t = p_t x_t + (1 - p_t) z_{t-1}`` with
        ``z_0 = x_0``, where ``x`` is the segment output gathered to its member bases.
        The carry crosses segment boundaries. It is solved exactly by
        :func:`ema_scan`, a parallel chunked scan, in float32.
        """
        hid = seg_repr.shape[-1]
        idx = seg_index.unsqueeze(-1).expand(-1, -1, hid)
        broadcast = torch.gather(seg_repr, 1, idx)  # repeat each segment to its members
        if not self.config.upsample_smoothing:
            return broadcast * mask.unsqueeze(-1).to(broadcast.dtype)

        out_dtype = torch.promote_types(broadcast.dtype, p.dtype)
        with torch.autocast(device_type=broadcast.device.type, enabled=False):
            p_f = p.float()
            b_f = broadcast.float()
            z_fwd = _BoundaryEMA.apply(p_f, b_f)
            if self.config.bidirectional_upsample:
                rev_idx = _valid_prefix_reversal_index(mask, broadcast.shape[1])
                rev_idx_h = rev_idx.unsqueeze(-1).expand_as(b_f)
                b_rev = torch.gather(b_f, 1, rev_idx_h)
                p_rev = torch.gather(p_f, 1, rev_idx)
                # Moving right-to-left from t+1 to t crosses edge (t, t+1), weight p[t+1].
                p_bwd = torch.cat([torch.ones_like(p_rev[:, :1]), p_rev[:, :-1]], dim=1)
                p_bwd = torch.where(mask, p_bwd, torch.zeros_like(p_bwd))
                z_bwd_rev = _BoundaryEMA.apply(p_bwd, b_rev)
                z_bwd = torch.gather(z_bwd_rev, 1, rev_idx_h)
                smoothed = (0.5 * (z_fwd + z_bwd)).to(out_dtype)
            else:
                smoothed = z_fwd.to(out_dtype)
        return smoothed * mask.unsqueeze(-1).to(smoothed.dtype)

    # ---- full down-sample pass --------------------------------------------------
    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        local_entropy: torch.Tensor | None = None,
        mirror: RouterMirror | None = None,
    ) -> TokenizerOutput:
        routed = self.route_full(h, mask, local_entropy, mirror)
        p, b_hard, b_gate, seg_index = routed.p, routed.b_hard, routed.b_gate, routed.seg_index
        intra_left: torch.Tensor | None = None
        intra_right: torch.Tensor | None = None
        h_pool = h
        if self.down_pos_left is not None and self.down_pos_right is not None:
            intra_left, intra_right = compute_intra_segment_offsets(
                b_hard, mask, self.config.max_intra_segment_pos
            )
            h_pool = h + self.down_pos_left(intra_left) + self.down_pos_right(intra_right)
        segments, seg_mask, n_seg = self.downsample(h_pool, p, b_hard, seg_index, mask)
        valid_len = mask.sum(dim=1).float()
        comp = (valid_len / n_seg.float()).mean()
        valid = mask.to(p.dtype)
        denom = valid.sum(dim=1).clamp_min(1.0)
        safe_p = p.clamp(_EPS, 1.0 - _EPS)
        boundary_entropy = (
            -(safe_p * safe_p.log() + (1.0 - safe_p) * (1.0 - safe_p).log())
            * valid
        ).sum(dim=1) / denom
        return TokenizerOutput(
            segments=segments,
            segment_mask=seg_mask,
            boundary_prob=p,
            boundaries=b_hard,
            boundary_gate=b_gate,
            seg_index=seg_index,
            input_mask=mask,
            compression_ratio=comp,
            n_segments=n_seg,
            boundary_rate=(b_hard * valid).sum(dim=1) / denom,
            mean_boundary_probability=(p * valid).sum(dim=1) / denom,
            boundary_entropy=boundary_entropy,
            forced_boundary_count=routed.forced_boundary_count,
            rar_adjusted_fraction=routed.rar_adjusted_fraction,
            effective_threshold=routed.effective_threshold,
            intra_left=intra_left,
            intra_right=intra_right,
        )
