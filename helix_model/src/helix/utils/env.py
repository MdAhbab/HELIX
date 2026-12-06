"""Environment introspection and device/dtype resolution.

HELIX must run its correctness tests with *no* custom CUDA kernels (plain PyTorch
SDPA + a portable pure-PyTorch SSM fallback), while still lighting up the fast
paths (``mamba-ssm``, FlashAttention-2, BF16) when they happen to be available on
the target RTX 5070 Ti (sm_120, CUDA 12.8+) under WSL2. This module centralises
that capability detection so the rest of the codebase never probes hardware ad hoc.
"""

from __future__ import annotations

import contextlib
import importlib.util
import platform
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache

import torch


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=1)
def has_mamba_ssm() -> bool:
    """Whether the optional accelerated ``mamba-ssm`` kernels are importable."""
    return _module_available("mamba_ssm")


@lru_cache(maxsize=1)
def has_flash_attention() -> bool:
    """Whether FlashAttention-2 kernels are importable.

    Note: PyTorch's ``scaled_dot_product_attention`` can dispatch to a fused flash
    kernel internally on CUDA regardless of this; this flag only reports the
    standalone ``flash_attn`` package used for explicit varlen paths.
    """
    return _module_available("flash_attn")


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve a concrete ``torch.device`` from a preference string.

    ``"auto"`` prefers CUDA, then Apple MPS, then CPU. An explicit request for an
    unavailable accelerator falls back to CPU with the choice left to the caller to
    log; we never raise here so tests stay portable across machines.
    """
    pref = preference.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref.startswith("cuda"):
        return torch.device(pref if torch.cuda.is_available() else "cpu")
    if pref == "mps":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device("cpu")


def _cuda_supports_bf16() -> bool:
    """Native BF16 support: compute capability 8.0 or newer (Ampere+).

    ``torch.cuda.is_bf16_supported()`` defaults to ``including_emulation=True`` and
    then reports True on a T4 (sm_75), where BF16 is emulated and slow, so the
    capability is checked directly.
    """
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return False
    return major >= 8


def resolve_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    """Pick a compute dtype for the given device.

    ``"auto"`` uses BF16 on CUDA GPUs with native support (sm_80+: A100, sm_120) and
    FP16 on older CUDA GPUs (e.g. a T4, sm_75); the trainer pairs FP16 with a
    ``GradScaler``. MPS and CPU stay in FP32 for numerical stability during
    correctness tests; autocast on those backends is handled by :func:`autocast_dtype`.
    """
    req = requested.lower()
    if req in {"fp32", "float32", "32"}:
        return torch.float32
    if req in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if req in {"fp16", "float16", "16"}:
        return torch.float16
    # auto
    if device.type == "cuda":
        return torch.bfloat16 if _cuda_supports_bf16() else torch.float16
    return torch.float32


def autocast_dtype(device: torch.device, requested: str = "auto") -> torch.dtype | None:
    """Return the dtype to use inside ``torch.autocast`` for ``device``.

    Returns ``None`` when autocast should be disabled (e.g. plain FP32 on CPU),
    letting the trainer skip the autocast context entirely.
    """
    dt = resolve_dtype(device, requested)
    if dt == torch.float32:
        return None
    if device.type == "cpu" and dt == torch.float16:
        # CPU autocast does not support fp16; fall back to bf16 which it does.
        return torch.bfloat16
    return dt


def autocast_context(
    device: torch.device | str, requested: str = "auto", *, cuda_only: bool = False
) -> contextlib.AbstractContextManager:
    """``torch.autocast`` for ``device`` and ``requested``, or a no-op context.

    ``cuda_only=True`` is for evaluation: CUDA runs in the training dtype, while CPU
    and MPS evaluation stay in FP32.
    """
    device = torch.device(device)
    if cuda_only and device.type != "cuda":
        return contextlib.nullcontext()
    dt = autocast_dtype(device, requested)
    if dt is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dt)


def inference_autocast(model: torch.nn.Module, device: torch.device | str):
    """Evaluation autocast with the dtype the model was trained with (CUDA only).

    The dtype is ``model.compute_dtype`` (set from ``HelixConfig.dtype`` by
    ``build_model`` and the trainer), defaulting to ``auto``.
    """
    return autocast_context(device, getattr(model, "compute_dtype", "auto"), cuda_only=True)


_DTYPE_NAMES = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}


@dataclass
class EnvReport:
    """A snapshot of the runtime environment, stored alongside every checkpoint."""

    python: str = ""
    platform: str = ""
    torch_version: str = ""
    cuda_available: bool = False
    cuda_version: str | None = None
    device_name: str | None = None
    device_capability: str | None = None
    bf16_supported: bool = False  # native BF16 (sm_80+), not emulation
    auto_dtype: str = "fp32"  # what dtype=auto resolves to on the default device
    mps_available: bool = False
    mamba_ssm: bool = False
    flash_attention: bool = False
    numpy_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        parts = [
            f"python={self.python}",
            f"torch={self.torch_version}",
            f"cuda={'yes' if self.cuda_available else 'no'}",
        ]
        if self.cuda_available:
            parts.append(f"gpu={self.device_name}({self.device_capability})")
            parts.append(f"bf16={'yes' if self.bf16_supported else 'no'}")
            parts.append(f"auto_dtype={self.auto_dtype}")
        elif self.mps_available:
            parts.append("gpu=mps")
        else:
            parts.append("gpu=cpu")
        parts.append(f"mamba_ssm={'yes' if self.mamba_ssm else 'no'}")
        parts.append(f"flash_attn={'yes' if self.flash_attention else 'no'}")
        return " ".join(parts)


def validate_environment() -> EnvReport:
    """Collect an :class:`EnvReport` describing the current machine.

    Purely informational: this never raises. The report is logged at startup and
    embedded in checkpoints so a run's provenance is reproducible.
    """
    try:
        import numpy as np

        numpy_version = np.__version__
    except Exception:
        numpy_version = ""

    report = EnvReport(
        python=".".join(map(str, sys.version_info[:3])),
        platform=platform.platform(),
        torch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_version=getattr(torch.version, "cuda", None),
        mps_available=torch.backends.mps.is_available(),
        bf16_supported=_cuda_supports_bf16(),
        auto_dtype=_DTYPE_NAMES[resolve_dtype(resolve_device("auto"), "auto")],
        mamba_ssm=has_mamba_ssm(),
        flash_attention=has_flash_attention(),
        numpy_version=numpy_version,
    )
    if report.cuda_available:
        try:
            report.device_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            report.device_capability = f"sm_{major}{minor}"
        except Exception:
            pass
    return report
