"""LDARNet-2M: the only public H-Net-style masked DNA language model.

``darlednik/LDARNet-2M`` is a bare ``.pt`` checkpoint with its config embedded; the
architecture is defined by the authors' repository (github.com/darlednik/ICML-LDARNet,
package ``ldar``), which this module fetches at a pinned commit. The checkpoint is read
with ``torch.load(weights_only=True)``, so no pickled code is executed.

The repository imports ``flash_attn`` for four things: FlashAttention-2 (Ampere and newer
only), a Triton RMSNorm, a Triton rotary embedding and the SwiGLU activation. A T4 (sm_75)
cannot run the first, so :func:`install_flash_attn_shim` registers pure-PyTorch stand-ins
for all four before ``ldar`` is imported. Mamba-2 itself (``mamba-ssm``) is still required and CUDA only.
"""

from __future__ import annotations

import io
import sys
import tarfile
import types
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.baselines.cnn import encode_ids
from helix.baselines.data import prep_sequence
from helix.baselines.hf import LoadedEncoder, cache_root
from helix.baselines.registry import ModelSpec

PAD_ID = 6  # LDARNet vocabulary: A C G T N [MASK] [PAD]


class LdarCollator:
    """Strings to ``{"input_ids", "attention_mask"}`` with LDARNet's byte vocabulary."""

    def __init__(self, max_nt: int):
        self.max_nt = max_nt

    def length(self, sequence: str) -> int:
        return min(len("".join(sequence.split())), self.max_nt)

    def __call__(self, sequences: Sequence[str]) -> dict[str, torch.Tensor]:
        arrays = [encode_ids(prep_sequence(s, "DNA", self.max_nt)) for s in sequences]
        width = max(1, max(len(a) for a in arrays))
        ids = torch.full((len(arrays), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(arrays), width), dtype=torch.long)
        for row, array in enumerate(arrays):
            ids[row, : len(array)] = torch.from_numpy(array.astype("int64"))
            mask[row, : len(array)] = 1
        return {"input_ids": ids, "attention_mask": mask}


# ----------------------------------------------------------------- flash_attn stand-ins
def _attend(q, k, v, softmax_scale, causal, window_size):
    """Scaled dot-product attention with FlashAttention's (left, right) window semantics.

    ``q, k, v`` are (batch, seqlen, heads, head_dim). Query ``i`` sees keys ``i - left`` to
    ``i + right``; a negative bound means unbounded on that side.
    """
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    length = q.shape[-2]
    left, right = window_size
    mask = None
    if left >= 0 or right >= 0 or causal:
        index = torch.arange(length, device=q.device)
        offset = index[None, :] - index[:, None]  # key - query
        mask = torch.ones(length, length, dtype=torch.bool, device=q.device)
        if left >= 0:
            mask &= offset >= -left
        if right >= 0:
            mask &= offset <= right
        if causal:
            mask &= offset <= 0
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=softmax_scale)
    return out.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False,
                              window_size=(-1, -1), **_unused):
    q, k, v = qkv.unbind(dim=2)
    return _attend(q, k, v, softmax_scale, causal, window_size)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None,
                                     causal=False, window_size=(-1, -1), **_unused):
    """qkv: (total, 3, heads, head_dim) packed by ``cu_seqlens`` -> (total, heads, head_dim)."""
    bounds = cu_seqlens.tolist()
    pieces = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        q, k, v = qkv[start:stop].unsqueeze(0).unbind(dim=2)
        pieces.append(_attend(q, k, v, softmax_scale, causal, window_size)[0])
    if not pieces:
        return qkv.new_zeros((0, qkv.shape[2], qkv.shape[3]))
    return torch.cat(pieces, dim=0)


class RMSNorm(nn.Module):
    """``flash_attn.ops.triton.layer_norm.RMSNorm`` (pre-norm form with a fused residual add)."""

    def __init__(self, hidden_size, eps=1e-5, dropout_p=0.0, device=None, dtype=None, **_unused):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x, residual=None, prenorm=False, residual_in_fp32=False, **_unused):
        summed = x if residual is None else x + residual.to(x.dtype)
        residual_out = summed.float() if residual_in_fp32 else summed
        wide = summed.float()
        normed = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (normed * self.weight.float()).to(x.dtype)
        return (out, residual_out) if prenorm else out


def _rotate_half(x, interleaved):
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary(x, cos, sin, seqlen_offsets=0, cu_seqlens=None, max_seqlen=None,
                 interleaved=False, inplace=False, conjugate=False):
    """``flash_attn.ops.triton.rotary.apply_rotary`` in PyTorch.

    ``x`` is (batch, seqlen, heads, head_dim), or (total, heads, head_dim) with
    ``cu_seqlens``; the first ``2 * cos.shape[-1]`` channels are rotated.
    """
    rotary_dim = cos.shape[-1] * 2
    if conjugate:
        sin = -sin
    if cu_seqlens is None:
        length = x.shape[1]
        position = torch.arange(length, device=x.device)
        if isinstance(seqlen_offsets, torch.Tensor):
            position = position[None, :] + seqlen_offsets[:, None].to(x.device)
        else:
            position = position + int(seqlen_offsets)
        c, s, target = cos[position], sin[position], x
    else:
        bounds = cu_seqlens.tolist()
        spans = [torch.arange(b - a, device=x.device) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        if isinstance(seqlen_offsets, torch.Tensor):
            spans = [span + int(seqlen_offsets[i]) for i, span in enumerate(spans)]
        else:
            spans = [span + int(seqlen_offsets) for span in spans]
        position = torch.cat(spans) if spans else torch.zeros(0, dtype=torch.long, device=x.device)
        c, s, target = cos[position], sin[position], x.unsqueeze(0)
    def pattern(t):
        return t.repeat_interleave(2, dim=-1) if interleaved else torch.cat([t, t], dim=-1)

    c, s = pattern(c).unsqueeze(-2), pattern(s).unsqueeze(-2)
    head = target[..., :rotary_dim]
    rotated = head.float() * c.float() + _rotate_half(head.float(), interleaved) * s.float()
    out = torch.cat([rotated.to(x.dtype), target[..., rotary_dim:]], dim=-1)
    if cu_seqlens is not None:
        out = out.squeeze(0)
    if inplace:
        x.copy_(out)
        return x
    return out


def swiglu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``flash_attn.ops.activations.swiglu``: silu(x) * y (``ldar/modules/mlp.py`` calls it)."""
    return F.silu(x) * y


def install_flash_attn_shim(force: bool = False) -> bool:
    """Register the stand-ins as ``flash_attn`` unless real FlashAttention-2 can run here.

    Returns True when the shim was installed. Must run before ``import ldar``.
    """
    if not force:
        if "flash_attn" in sys.modules and not getattr(sys.modules["flash_attn"], "__helix_shim__", False):
            return False
        ampere = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        try:
            import flash_attn  # noqa: F401

            if ampere:
                return False
        except ImportError:
            pass
    package: Any = types.ModuleType("flash_attn")
    package.__helix_shim__ = True
    package.__path__ = []  # marks it as a package for submodule imports
    package.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
    package.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    ops: Any = types.ModuleType("flash_attn.ops")
    triton: Any = types.ModuleType("flash_attn.ops.triton")
    layer_norm: Any = types.ModuleType("flash_attn.ops.triton.layer_norm")
    rotary: Any = types.ModuleType("flash_attn.ops.triton.rotary")
    activations: Any = types.ModuleType("flash_attn.ops.activations")
    for module in (ops, triton):
        module.__path__ = []
    layer_norm.RMSNorm = RMSNorm
    rotary.apply_rotary = apply_rotary
    activations.swiglu = swiglu
    package.ops, ops.triton, ops.activations = ops, triton, activations
    triton.layer_norm, triton.rotary = layer_norm, rotary
    for name, module in (("flash_attn", package), ("flash_attn.ops", ops), ("flash_attn.ops.triton", triton),
                         ("flash_attn.ops.triton.layer_norm", layer_norm),
                         ("flash_attn.ops.triton.rotary", rotary),
                         ("flash_attn.ops.activations", activations)):
        sys.modules[name] = module
    return True


# ------------------------------------------------------------------------------ loader
def ensure_ldar_code(spec: ModelSpec) -> Path:
    """The directory that contains the ``ldar`` package, fetched at the pinned commit."""
    repo = spec.extra["code_repo"].rstrip("/")
    revision = spec.extra["code_revision"]
    root = cache_root() / "ICML-LDARNet" / revision[:12]
    if not (root / "ldar" / "__init__.py").exists():
        url = f"{repo}/archive/{revision}.tar.gz"
        request = urllib.request.Request(url, headers={"User-Agent": "helix-baselines"})
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 (pinned https URL)
            data = response.read()
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                parts = Path(member.name).parts
                if len(parts) < 2 or parts[1] != "ldar" or not (member.isfile() or member.isdir()):
                    continue
                target = (root / Path(*parts[1:])).resolve()
                if root.resolve() not in target.parents and target != root.resolve():
                    raise ValueError(f"Unsafe path in the LDARNet archive: {member.name}")
                member.name = str(Path(*parts[1:]).as_posix())
                archive.extract(member, root)
    return root


def load_ldarnet(spec: ModelSpec) -> tuple[LoadedEncoder, LdarCollator]:
    """Build LDARNet-2M from the pinned code and checkpoint; return it with its collator."""
    install_flash_attn_shim()
    code = ensure_ldar_code(spec)
    if str(code) not in sys.path:
        # Appended, never inserted first: a third-party repo's top-level folders (this one has
        # evaluation/, scripts/, notebooks/) must not shadow installed packages or helix itself.
        sys.path.append(str(code))
    try:
        from ldar.models.config_ldar import AttnConfig, LDarConfig, SSMConfig
        from ldar.models.mixer_seq import LDarForMaskedLM
    except ImportError as exc:
        raise ImportError(
            f"LDARNet needs mamba-ssm (Mamba-2 kernels, CUDA), einops and optree: {exc}"
        ) from exc
    from huggingface_hub import hf_hub_download

    assert spec.hf_id is not None
    path = hf_hub_download(spec.hf_id, spec.extra["checkpoint_file"], revision=spec.revision)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    raw = dict(payload["config"])
    raw["ssm_cfg"] = SSMConfig(**raw["ssm_cfg"])
    raw["attn_cfg"] = AttnConfig(**raw["attn_cfg"])
    config = LDarConfig(**raw)
    model = LDarForMaskedLM(config)
    missing, _ = model.load_state_dict(payload.get("model", payload), strict=False)
    if missing:
        raise RuntimeError(f"LDARNet checkpoint mismatch, missing keys: {missing[:5]}")
    model.lm_head = nn.Identity()  # only the hidden states are used
    model.train()
    return LoadedEncoder(model, None, "ldarnet"), LdarCollator(spec.max_nt)
