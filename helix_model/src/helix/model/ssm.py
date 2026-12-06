"""Bidirectional selective state-space (Mamba) blocks.

The backbone's sub-quadratic mixing comes from selective SSM (Mamba / S6) layers. One
module, :class:`MambaMixer`, owns the parameters on every device. Its names and
parameterisation match ``mamba_ssm.Mamba`` (``in_proj`` -> (x, z), depthwise causal
``conv1d``, ``x_proj`` split [dt, B, C], ``softplus(dt_proj(dt))``, ``A = -exp(A_log)``,
``D`` skip, ``y * silu(z)``, ``out_proj``), and so does its initialisation. The scan
itself has two routes that share that single ``state_dict``:

* **fused**: ``mamba_ssm``'s ``selective_scan_fn`` (and ``causal_conv1d_fn`` when the
  ``causal-conv1d`` package is installed), used when the input is on a CUDA device;
* **portable**: pure PyTorch on CPU/MPS/CUDA with no custom kernels, either the
  chunk-parallel recurrence (:func:`selective_scan_chunked`, the default) or the
  loop-free SSD-style scan (:func:`selective_scan_ssd`), chosen by
  ``backbone.ssm_portable_scan``.

The route is chosen per forward from the device the input actually lives on, so a
checkpoint trained on either route loads and runs on the other without key conversion.

``BiMamba`` runs the mixer forward and on the reversed sequence and averages the two,
with parameters tied across directions (Caduceus-style), giving a bidirectional
encoder suitable for MLM. Both directions go through the mixer as one batch.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import BackboneConfig
from helix.utils.env import has_mamba_ssm

# Tokens per chunk of the chunk-parallel recurrence. ``None`` picks the power of two
# nearest above sqrt(L), clamped to [8, 64], which minimises its sequential steps
# (``chunk`` in-chunk steps plus ``L / chunk`` carry steps).
SCAN_CHUNK: int | None = None
# Tokens per chunk of the SSD-style scan. Its decay tensor holds ``chunk`` times the
# state history, so short chunks are cheaper; carries recurse with the same width.
SSD_CHUNK = 16
# Workspace bound of the memory-bounded portable scan, in float32 elements of the
# largest per-block tensor (the state history for the recurrence, the pairwise decay
# tensor for SSD). Rows (and, for very long rows, channels) are split into blocks of
# at most this size. 2**25 elements is 128 MB.
SCAN_BLOCK_ELEMENTS = 1 << 25


def _auto_chunk(length: int) -> int:
    """Power of two nearest above ``sqrt(length)``, clamped to ``[8, 64]``."""
    target = math.sqrt(max(1, length))
    return int(min(64, max(8, 2 ** math.ceil(math.log2(target)))))


@lru_cache(maxsize=64)
def _tril(width: int, device: torch.device, diagonal: int = 0) -> torch.Tensor:
    """Cached lower-triangular boolean mask (``diagonal=-1`` excludes the diagonal)."""
    return torch.ones(width, width, dtype=torch.bool, device=device).tril(diagonal)


def selective_scan_reference(
    u: torch.Tensor,  # (B, L, D)
    delta: torch.Tensor,  # (B, L, D), already softplus'd
    A: torch.Tensor,  # (D, N), negative
    B: torch.Tensor,  # (B, L, N)
    C: torch.Tensor,  # (B, L, N)
    D: torch.Tensor,  # (D,)
) -> torch.Tensor:
    """Sequential selective scan, one Python step per token.

    ``h_t = exp(dt_t * A) h_{t-1} + dt_t * B_t * x_t``,  ``y_t = C_t . h_t + D * x_t``.
    This is the original portable implementation, kept as the reference that the
    portable scans are tested against. It is far slower on every device.
    """
    b_size, length, d_inner = u.shape
    h = u.new_zeros(b_size, d_inner, A.shape[-1])
    ys = []
    for t in range(length):
        dt_t = delta[:, t].unsqueeze(-1)  # (B, d_inner, 1)
        dA = torch.exp(dt_t * A)  # (B, d_inner, d_state)
        dBx = dt_t * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)  # (B, d_inner, N)
        h = dA * h + dBx
        ys.append((h * C[:, t].unsqueeze(1)).sum(dim=-1))  # (B, d_inner)
    y = torch.stack(ys, dim=1)  # (B, L, d_inner)
    return y + u * D


# ---- chunk-parallel recurrence -----------------------------------------------------
def _recurrent_core(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk: int | None,
) -> torch.Tensor:
    """``sum_n C_t h_t`` (no ``D`` skip) of float32 inputs; see :func:`selective_scan_chunked`."""
    b_size, length, d_inner = u.shape
    n_state = A.shape[-1]
    width = max(1, min(chunk or _auto_chunk(length), length))
    n_chunks = math.ceil(length / width)
    pad = n_chunks * width - length
    if pad:
        # A zero step size means no decay (exp(0) = 1) and no input, so the padded
        # tail leaves every carried state unchanged; its outputs are dropped below.
        u, delta, B, C = (F.pad(t, (0, 0, 0, pad)) for t in (u, delta, B, C))

    def time_major(t: torch.Tensor) -> torch.Tensor:  # (B, c*T, X) -> (T, B, c, X)
        return t.reshape(b_size, n_chunks, width, -1).permute(2, 0, 1, 3).contiguous()

    # Time-major layout: every per-step slice below is contiguous, and ``unbind``
    # (whose backward is a single stack) replaces per-step indexing, which would
    # make autograd allocate a full-size zero gradient for every step.
    delta_t, u_t, B_t, C_t = (time_major(t) for t in (delta, u, B, C))
    log_decay = delta_t.unsqueeze(-1) * A  # (T, B, c, D, N), <= 0
    drive = (delta_t * u_t).unsqueeze(-1) * B_t.unsqueeze(-2)  # dt * B * x

    # 1) Intra-chunk states with a zero initial state, every chunk at once.
    decay_steps = log_decay.exp().unbind(0)
    drive_steps = drive.unbind(0)
    h = drive_steps[0]
    states = [h]
    for t in range(1, width):
        h = torch.addcmul(drive_steps[t], decay_steps[t], h)
        states.append(h)
    hidden = torch.stack(states, dim=0)  # (T, B, c, D, N)

    # 2) Sequential scan over chunk carries (n_chunks steps).
    if n_chunks > 1:
        # S_t = A * cumsum(dt), <= 0 and non-increasing in a chunk. Summing dt over
        # (T, B, c, D) before scaling by A is N times less work than a cumulative sum
        # of the (T, B, c, D, N) log decays, and just as accurate (no cancellation).
        cum_log = delta_t.cumsum(dim=0).unsqueeze(-1) * A
        chunk_decay = cum_log[-1].exp().unbind(1)  # per chunk: (B, D, N)
        chunk_end = states[-1].unbind(1)
        carry = chunk_end[0].new_zeros(b_size, d_inner, n_state)
        carries = [carry]
        for k in range(n_chunks - 1):
            carry = torch.addcmul(chunk_end[k], chunk_decay[k], carry)
            carries.append(carry)
        carry_in = torch.stack(carries, dim=1)  # (B, c, D, N): state entering each chunk
        # 3) Inject the carry, decayed from the chunk start: exp(S_t) with S_t <= 0.
        hidden = torch.addcmul(hidden, cum_log.exp(), carry_in)

    y = (hidden @ C_t.unsqueeze(-1)).squeeze(-1)  # (T, B, c, D): C_t . h_t as a matmul
    return y.permute(1, 2, 0, 3).reshape(b_size, n_chunks * width, d_inner)[:, :length]


# ---- SSD-style scan ----------------------------------------------------------------
def _pair_decay(step: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Within-chunk decay matrix ``exp(A * sum_{s < r <= t} step_r)``: (b, c, t, s, D, N).

    ``step`` is ``(b, c, T, D)`` and non-negative. The segment sums are a cumulative
    sum of the masked steps, not a difference of two prefix sums, so they carry no
    cancellation error (with prefix differences, a chunk of strong decay loses about
    1e-3 relative accuracy). The exponent ``A * segsum`` is never positive. Above the
    diagonal the segment sum is 0 (``exp = 1``); callers mask those entries.
    """
    b_size, n_chunks, width, d_inner = step.shape
    seg = step.unsqueeze(3).expand(b_size, n_chunks, width, width, d_inner)
    seg = seg.masked_fill(~_tril(width, step.device, -1)[:, :, None], 0.0).cumsum(dim=2)
    return torch.exp(seg.unsqueeze(-1) * A)


def _carry_states(
    step: torch.Tensor, drive: torch.Tensor, A: torch.Tensor, chunk: int
) -> torch.Tensor:
    """All states of ``h_i = exp(A * step_i) h_{i-1} + drive_i`` (``h_{-1} = 0``).

    ``step`` is ``(b, S, D)``, ``drive`` is ``(b, S, D, N)``. The same SSD form as the
    main scan: masked within-chunk decay matrices contracted with the drives, and the
    chunk ends carried by recursion on a sequence ``chunk`` times shorter, so the depth
    is ``log_chunk(S)`` and no loop runs over steps or chunks.
    """
    b_size, steps, d_inner, n_state = drive.shape
    width = max(1, min(chunk, steps))
    n_chunks = -(-steps // width)
    pad = n_chunks * width - steps
    if pad:
        step = F.pad(step, (0, 0, 0, pad))
        drive = F.pad(drive, (0, 0, 0, 0, 0, pad))
    step = step.reshape(b_size, n_chunks, width, d_inner)
    decay = _pair_decay(step, A) * _tril(width, drive.device)[:, :, None, None]
    states = torch.einsum(
        "bctsdn,bcsdn->bctdn", decay, drive.reshape(b_size, n_chunks, width, d_inner, n_state)
    )
    if n_chunks > 1:
        cum = step.cumsum(dim=2)
        carry = _carry_states(cum[:, :-1, -1], states[:, :-1, -1], A, chunk)
        inject = torch.exp(cum[:, 1:].unsqueeze(-1) * A) * carry.unsqueeze(2)
        states = torch.cat([states[:, :1], states[:, 1:] + inject], dim=1)
    return states.reshape(b_size, n_chunks * width, d_inner, n_state)[:, :steps]


def _ssd_core(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk: int | None,
) -> torch.Tensor:
    """``sum_n C_t h_t`` (no ``D`` skip) of float32 inputs; see :func:`selective_scan_ssd`."""
    b_size, length, d_inner = u.shape
    n_state = A.shape[-1]
    width = max(1, min(chunk or SSD_CHUNK, length))
    n_chunks = -(-length // width)
    pad = n_chunks * width - length
    if pad:
        # Zero steps and inputs: no decay and no drive, and the tail is dropped below.
        u, delta, B, C = (F.pad(t, (0, 0, 0, pad)) for t in (u, delta, B, C))
    shape = (b_size, n_chunks, width)
    step = delta.reshape(*shape, d_inner)
    x = (delta * u).reshape(*shape, d_inner)
    B_c, C_c = B.reshape(*shape, n_state), C.reshape(*shape, n_state)
    # 1) Within each chunk: y_t = sum_{s <= t} sum_n C_tn B_sn exp(A_n segsum_ts) x_s.
    decay = _pair_decay(step, A)  # (b, c, t, s, D, N)
    gram = (C_c.unsqueeze(3) * B_c.unsqueeze(2)) * _tril(width, u.device)[:, :, None]
    kernel = torch.einsum("bctsdn,bctsn->bctsd", decay, gram)  # masked by the gram
    y = torch.einsum("bctsd,bcsd->bctd", kernel, x)
    if n_chunks > 1:
        # 2) Chunk-end states from a zero state: the last row of the decay matrix.
        end = torch.einsum(
            "bcsdn,bcsd->bcdn", decay[:, :-1, -1] * B_c[:, :-1].unsqueeze(-2), x[:, :-1]
        )
        # 3) State entering chunk c + 1: the same scan over chunk totals and ends.
        cum = step.cumsum(dim=2)
        carry = _carry_states(cum[:, :-1, -1], end, A, width)  # (b, c - 1, D, N)
        # 4) Inject it, decayed from the chunk start: exp(A * S_t) with A * S_t <= 0.
        inject = torch.exp(cum[:, 1:].unsqueeze(-1) * A) * carry.unsqueeze(2)
        y_carry = torch.einsum("bctdn,bctn->bctd", inject, C_c[:, 1:])
        y = torch.cat([y[:, :1], y[:, 1:] + y_carry], dim=1)
    return y.reshape(b_size, n_chunks * width, d_inner)[:, :length]


# ---- memory-bounded evaluation -------------------------------------------------------
_CORES = {"chunked": _recurrent_core, "ssd": _ssd_core}


def _scan_blocks(
    method: str, shape: tuple[int, int, int, int], chunk: int | None
) -> list[tuple[slice, slice]]:
    """``(rows, channels)`` blocks whose largest tensor fits in :data:`SCAN_BLOCK_ELEMENTS`."""
    b_size, length, d_inner, n_state = shape
    width = (chunk or SSD_CHUNK) if method == "ssd" else 1
    per_channel = max(1, length + width) * width * n_state  # elements per (row, channel)
    channels = max(1, min(d_inner, SCAN_BLOCK_ELEMENTS // per_channel))
    rows = max(1, min(b_size, SCAN_BLOCK_ELEMENTS // (per_channel * channels)))
    return [
        (slice(r, min(r + rows, b_size)), slice(c, min(c + channels, d_inner)))
        for r in range(0, b_size, rows)
        for c in range(0, d_inner, channels)
    ]


class _BlockwiseScan(torch.autograd.Function):
    """Portable scan evaluated block by block, with recomputation in the backward pass.

    Rows (and channels of very long rows) are independent recurrences, so the scan of
    every ``(rows, channels)`` block is exact on its own. Only the inputs are saved
    (``O(B L D)``, against several ``(B, L, D, N)`` state tensors for autograd through
    the scan), and the backward pass rebuilds one block's graph at a time. The peak
    workspace is therefore one block's, which is what lets the backbone train without
    activation checkpointing on the portable route.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        method: str,
        chunk: int | None,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        core = _CORES[method]
        blocks = _scan_blocks(method, (*u.shape, A.shape[-1]), chunk)
        y = u.new_empty(u.shape)
        for rows, chans in blocks:
            y[rows, :, chans] = core(
                u[rows, :, chans], delta[rows, :, chans], A[chans], B[rows], C[rows], chunk
            )
        ctx.save_for_backward(u, delta, A, B, C)
        ctx.method, ctx.chunk, ctx.blocks = method, chunk, blocks
        return y

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        u, delta, A, B, C = ctx.saved_tensors
        core = _CORES[ctx.method]
        grads = [torch.zeros_like(t) for t in (u, delta, A, B, C)]
        for rows, chans in ctx.blocks:
            leaves = tuple(
                t.detach().requires_grad_(True)
                for t in (u[rows, :, chans], delta[rows, :, chans], A[chans], B[rows], C[rows])
            )
            with torch.enable_grad(), torch.autocast(u.device.type, enabled=False):
                y = core(leaves[0], leaves[1], leaves[2], leaves[3], leaves[4], ctx.chunk)
            parts = torch.autograd.grad(
                y, leaves, grad[rows, :, chans].float(), allow_unused=True
            )
            targets = (
                grads[0][rows, :, chans], grads[1][rows, :, chans], grads[2][chans],
                grads[3][rows], grads[4][rows],
            )
            for target, part in zip(targets, parts, strict=True):
                if part is not None:
                    target += part
        return (None, None, *grads)


def selective_scan(
    u: torch.Tensor,  # (B, L, D)
    delta: torch.Tensor,  # (B, L, D), already softplus'd
    A: torch.Tensor,  # (D, N), negative
    B: torch.Tensor,  # (B, L, N)
    C: torch.Tensor,  # (B, L, N)
    D: torch.Tensor,  # (D,)
    *,
    method: str = "chunked",
    chunk: int | None = None,
    memory_bounded: bool = False,
) -> torch.Tensor:
    """Portable selective scan, exact against :func:`selective_scan_reference`.

    ``method`` is ``chunked`` (:func:`selective_scan_chunked`) or ``ssd``
    (:func:`selective_scan_ssd`). Everything runs in float32 with autocast disabled.
    ``memory_bounded`` evaluates the scan in blocks and recomputes it in the backward
    pass (:class:`_BlockwiseScan`): the saved activations shrink from several
    ``(B, L, D, N)`` tensors to the inputs, for about one extra forward of the scan.
    """
    if method not in _CORES:
        raise ValueError(f"Unknown portable scan {method!r}; use chunked or ssd")
    if u.shape[1] == 0:
        return u.float() * D.float()
    with torch.autocast(u.device.type, enabled=False):
        args = (u.float(), delta.float(), A.float(), B.float(), C.float())
        skip = args[0] * D.float()
        if not memory_bounded:
            return _CORES[method](*args, chunk) + skip
        return _BlockwiseScan.apply(method, chunk, *args) + skip


def selective_scan_chunked(
    u: torch.Tensor,  # (B, L, D)
    delta: torch.Tensor,  # (B, L, D), already softplus'd
    A: torch.Tensor,  # (D, N), negative
    B: torch.Tensor,  # (B, L, N)
    C: torch.Tensor,  # (B, L, N)
    D: torch.Tensor,  # (D,)
    chunk: int | None = SCAN_CHUNK,
) -> torch.Tensor:
    """Exact chunk-parallel recurrence (same result as :func:`selective_scan_reference`).

    The sequence is cut into chunks of ``chunk`` tokens (default: a power of two near
    ``sqrt(L)``) and solved in three passes:

    1. **Intra-chunk states** from a zero initial state. All chunks advance together,
       so this loop has ``chunk`` steps, not ``L``.
    2. **Chunk carries**: a short sequential scan over the ``L / chunk`` chunk-end
       states, each decayed by its chunk's total decay ``exp(sum dt * A)``.
    3. **Carry injection**: ``h_t += exp(S_t) * carry_in``, where ``S_t`` is the
       cumulative log decay ``sum dt * A`` from the chunk start. ``S_t <= 0``, so only
       non-positive log decays are ever exponentiated and nothing can overflow.

    It touches each ``(B, L, D, N)`` state about a dozen times, which is the least
    memory traffic of the portable scans; the price is ``chunk + L / chunk`` small
    sequential steps (27 at L = 176). :func:`selective_scan_ssd` has no step loop but
    ``chunk`` times the traffic (see its docstring).
    """
    return selective_scan(u, delta, A, B, C, D, method="chunked", chunk=chunk)


def selective_scan_ssd(
    u: torch.Tensor,  # (B, L, D)
    delta: torch.Tensor,  # (B, L, D), already softplus'd
    A: torch.Tensor,  # (D, N), negative
    B: torch.Tensor,  # (B, L, N)
    C: torch.Tensor,  # (B, L, N)
    D: torch.Tensor,  # (D,)
    chunk: int = SSD_CHUNK,
) -> torch.Tensor:
    """Exact SSD-style (state-space duality) scan with no loop over positions or chunks.

    Within a chunk of ``Q`` tokens, unrolling the recurrence gives
    ``y_t = sum_{s <= t} sum_n C_tn B_sn exp(A_dn sum_{s < r <= t} dt_rd) dt_sd u_sd``:
    a masked lower-triangular decay matrix built from cumulative log decays (every
    exponent is non-positive), contracted with batched einsums. Chunk-end states (the
    last row of that matrix) are carried across chunks by the same construction on the
    chunk totals, recursively (:func:`_carry_states`), then injected with
    ``exp(A * S_t)``.

    Mamba-2's SSD shares one decay per head, so its decay matrix is ``(Q, Q)`` per head.
    Mamba-1's decay differs for every (channel, state) pair, so here it is
    ``(Q, Q, D, N)`` per chunk: ``Q`` times the whole state history. The scan is
    therefore launch-light (about 30 tensor ops per call, independent of ``L``) but
    moves several times more memory than :func:`selective_scan_chunked`; see
    ``../planning/archive/changes_perf.md`` for measurements. The memory-bounded mode of
    :func:`selective_scan` caps the workspace.
    """
    return selective_scan(u, delta, A, B, C, D, method="ssd", chunk=chunk)


class SelectiveSSM(nn.Module):
    """Selective state-space parameters and the portable scan (the S6 core of Mamba).

    Implements the input-dependent (selective) recurrence
    ``h_t = exp(dt_t * A) h_{t-1} + dt_t * B_t * x_t``,  ``y_t = C_t . h_t + D * x_t``
    with :func:`selective_scan` (``scan`` = ``chunked`` or ``ssd``). On a CUDA device
    with gradients enabled the scan is memory-bounded (recomputed in backward) unless
    ``memory_bounded`` is switched off, which the backbone does while it checkpoints
    activations itself. The initialisation is Mamba's: ``dt_proj``
    weights uniform in ``+-dt_rank**-0.5``, a ``dt_proj`` bias equal to the inverse
    softplus of step sizes log-uniform in ``[dt_min, dt_max]``, ``A = 1..N`` per channel
    and ``D = 1``. ``A_log`` and ``D`` are excluded from weight decay.
    """

    def __init__(
        self,
        d_inner: int,
        d_state: int,
        dt_rank: int,
        *,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        scan: str = "chunked",
    ):
        super().__init__()
        if scan not in _CORES:
            raise ValueError(f"Unknown portable scan {scan!r}; use chunked or ssd")
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.scan = scan
        self.memory_bounded = True
        # x-dependent projections producing (dt, B, C).
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        dt_init_std = dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        with torch.no_grad():
            # Inverse softplus, so softplus(bias) starts at the sampled step size.
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        # A is parameterised in log space and kept negative (stable decay).
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
        self.D._no_weight_decay = True  # type: ignore[attr-defined]

    def project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the input-dependent ``(dt_low_rank, B, C)`` for ``x`` (B, L, d_inner)."""
        proj = self.x_proj(x)  # (B, L, dt_rank + 2N)
        dt, B, C = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        return dt, B, C

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, d_inner)
        dt, B, C = self.project(x)
        delta = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state), negative
        bounded = self.memory_bounded and x.is_cuda and torch.is_grad_enabled()
        return selective_scan(
            x, delta, A, B, C, self.D, method=self.scan, memory_bounded=bounded
        )


# ---- fused-kernel route --------------------------------------------------------
# Process-wide state of the fused route in ``auto`` mode. A kernel that fails on the
# first forward (typically "no kernel image is available" on an unsupported GPU)
# disables the route for every mixer; once one fused forward has succeeded, later
# errors are real errors and propagate.
_FUSED_STATE = {"disabled": False, "verified": False}


def fused_route_active() -> bool:
    """Whether a fused selective scan has run in this process (and was not disabled)."""
    return _FUSED_STATE["verified"] and not _FUSED_STATE["disabled"]


@lru_cache(maxsize=1)
def _fused_kernels() -> tuple[Callable | None, Callable | None]:
    """Return ``(selective_scan_fn, causal_conv1d_fn)``; either may be ``None``.

    Importing ``selective_scan_interface`` also imports the compiled
    ``selective_scan_cuda`` extension, which a source build can omit
    (``MAMBA_KEEP_CUDA_BUILD``), so a failed import means no fused route.
    """
    if not has_mamba_ssm():
        return None, None
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except Exception:
        return None, None
    try:
        from causal_conv1d import causal_conv1d_fn
    except Exception:
        causal_conv1d_fn = None
    return selective_scan_fn, causal_conv1d_fn


def _fused_device(x: torch.Tensor) -> bool:
    """Whether ``x`` lives on a device the fused kernels support."""
    return x.is_cuda


class MambaMixer(nn.Module):
    """A single-direction Mamba mixer: gated causal conv + selective SSM.

    ``config.ssm_backend`` picks the scan route per forward: ``portable`` always runs
    the pure-PyTorch scan; ``auto`` runs the fused kernels on CUDA inputs when they are
    importable and falls back (with a warning) if they fail on the first forward;
    ``mamba`` requires the fused kernels and raises instead of falling back.
    """

    def __init__(self, config: BackboneConfig):
        super().__init__()
        d = config.hidden_size
        self.backend = config.ssm_backend
        self.d_inner = config.ssm_expand * d
        dt_rank = max(1, d // 16)  # Mamba's ceil(d / 16) when d % 16 == 0
        self.in_proj = nn.Linear(d, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=config.ssm_conv_width,
            groups=self.d_inner,
            padding=config.ssm_conv_width - 1,  # causal padding
            bias=True,
        )
        self.ssm = SelectiveSSM(
            self.d_inner, config.ssm_state_dim, dt_rank, scan=config.ssm_portable_scan
        )
        self.out_proj = nn.Linear(self.d_inner, d, bias=False)
        self._conv_width = config.ssm_conv_width

    def _use_fused(self, x: torch.Tensor) -> bool:
        if self.backend == "portable":
            return False
        on_device = _fused_device(x)
        available = _fused_kernels()[0] is not None
        if self.backend == "mamba":
            if not (on_device and available):
                raise RuntimeError(
                    "ssm_backend=mamba requires CUDA inputs and an importable "
                    "mamba_ssm selective_scan_fn; use ssm_backend=auto or portable"
                )
            return True
        return on_device and available and not _FUSED_STATE["disabled"]

    def _fused_forward(self, x_in: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Gated conv + scan with mamba-ssm's kernels, using this module's parameters."""
        scan_fn, conv_fn = _fused_kernels()
        assert scan_fn is not None
        length = x_in.shape[1]
        x_t = x_in.transpose(1, 2).contiguous()  # (B, D, L), Mamba's layout
        if conv_fn is not None:
            x_c = conv_fn(x_t, self.conv1d.weight.squeeze(1), self.conv1d.bias, activation="silu")
        else:
            x_c = F.silu(self.conv1d(x_t)[..., :length]).contiguous()
        ssm = self.ssm
        dt, B, C = ssm.project(x_c.transpose(1, 2))
        # dt_proj's bias is added in float32 inside the kernel (delta_bias), as in Mamba.
        delta = F.linear(dt, ssm.dt_proj.weight).transpose(1, 2)  # (B, D, L)
        dtype = x_c.dtype
        y = scan_fn(
            x_c,
            delta.to(dtype).contiguous(),
            -torch.exp(ssm.A_log.float()),
            B.transpose(1, 2).to(dtype).contiguous(),
            C.transpose(1, 2).to(dtype).contiguous(),
            ssm.D.float(),
            z=z.transpose(1, 2).to(dtype).contiguous(),
            delta_bias=ssm.dt_proj.bias.float(),
            delta_softplus=True,
        )
        return y.transpose(1, 2)  # (B, L, D), already gated by silu(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, d)
        length = x.shape[1]
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)
        if self._use_fused(x):
            try:
                y = self._fused_forward(x_in, z)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as err:
                if self.backend == "mamba" or _FUSED_STATE["verified"]:
                    raise
                _FUSED_STATE["disabled"] = True
                warnings.warn(
                    "mamba-ssm fused selective scan failed on the first forward "
                    f"({type(err).__name__}: {err}); ssm_backend=auto falls back to the "
                    "portable PyTorch scan for this process. Parameters are shared, so "
                    "checkpoints stay compatible. Set ssm_backend=mamba to fail instead.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                _FUSED_STATE["verified"] = True
                return self.out_proj(y)
        # Causal depthwise conv (trim right padding to keep length L).
        x_c = self.conv1d(x_in.transpose(1, 2))[:, :, :length].transpose(1, 2)
        x_c = F.silu(x_c)
        y = self.ssm(x_c)
        y = y * F.silu(z)
        return self.out_proj(y)


def _reversal_index(mask: torch.Tensor, length: int) -> torch.Tensor:
    """``(B, L)`` gather index that reverses each row's valid prefix (an involution)."""
    lengths = mask.sum(dim=1, keepdim=True)  # (B, 1)
    positions = torch.arange(length, device=mask.device).unsqueeze(0)  # (1, L)
    return torch.where(positions < lengths, lengths - 1 - positions, positions)


def _reverse_valid_prefix(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Reverse each row's valid (left-aligned) prefix and leave padding in place.

    A plain ``torch.flip`` would move right padding in front of the valid tokens,
    and the causal conv bias plus the SSM state would then carry padding into them,
    making outputs depend on how much padding the batch has. The map is its own
    inverse.
    """
    if mask is None:
        return torch.flip(x, dims=[1])
    index = _reversal_index(mask, x.shape[1])
    return torch.gather(x, 1, index.unsqueeze(-1).expand_as(x))


class BiMamba(nn.Module):
    """Parameter-tied bidirectional Mamba (Caduceus BiMamba).

    Runs the mixer on the sequence and on its reverse, then averages. Masks are
    assumed to be right-padded prefixes (true for tokens and segments). Only the
    valid prefix is reversed, so in both directions the causal mixer reaches the
    padding after every valid token and outputs do not depend on batch padding.
    The two directions are stacked along the batch and go through the mixer in one
    call (rows are independent, so this is exact): half the kernel launches, and one
    fused selective scan instead of two.
    """

    def __init__(self, config: BackboneConfig):
        super().__init__()
        self.mixer = _build_mixer(config)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_size = x.shape[0]
        if mask is None:
            both = self.mixer(torch.cat([x, torch.flip(x, dims=[1])], dim=0))
            forward, reverse = both[:b_size], torch.flip(both[b_size:], dims=[1])
        else:
            x = x * mask.unsqueeze(-1).to(x.dtype)
            index = _reversal_index(mask, x.shape[1]).unsqueeze(-1).expand_as(x)
            both = self.mixer(torch.cat([x, torch.gather(x, 1, index)], dim=0))
            forward, reverse = both[:b_size], torch.gather(both[b_size:], 1, index)
        out = 0.5 * (forward + reverse)
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


def _build_mixer(config: BackboneConfig) -> nn.Module:
    """Validate the SSM backend and build the mixer.

    Every backend builds the same :class:`MambaMixer` (same parameter names), so no
    checkpoint conversion is ever needed between routes. ``mamba`` fails at build time
    on a machine that has no CUDA device or no mamba-ssm package, instead of silently
    changing speed; ``auto`` decides per forward from the input's device.
    """
    backend = config.ssm_backend
    if backend not in {"auto", "portable", "mamba"}:
        raise ValueError(f"Unknown ssm_backend {backend!r}; use auto, portable, or mamba")
    if backend == "mamba" and not (has_mamba_ssm() and torch.cuda.is_available()):
        raise RuntimeError(
            "ssm_backend=mamba requires the mamba-ssm package and a CUDA device; "
            "use ssm_backend=portable (or auto) on this machine"
        )
    return MambaMixer(config)
