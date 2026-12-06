"""LoRA adapters as the mechanism of continual learning.

A frozen ``nn.Linear`` is wrapped by :class:`LoRALinear`, which can hold *multiple*
named low-rank adapters (one per domain/task). ``ΔW_t = (α/r) B_t A_t`` with ``A``
zero-free (Kaiming) and ``B`` zero-init so a fresh adapter starts as identity. Rank
is fixed when the adapter is created. PEARL-style dynamic rank is not implemented.
The active adapter is selected per known domain, or several are mixed by a learned router.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.dropout(x) @ self.A.t() @ self.B.t()) * self.scaling


class LoRALinear(nn.Module):
    """Frozen base linear + a registry of named LoRA adapters.

    Modes: no active adapter (base only); a single active adapter (known-domain
    routing); or a mixture ``{name: weight}`` where weights may be per-sample ``(B,)``
    tensors (learned routing).
    """

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.adapters = nn.ModuleDict()
        self.active: str | None = None
        self._mixture: dict[str, torch.Tensor] | None = None

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def add_adapter(self, name: str, rank: int, alpha: float, dropout: float) -> None:
        self.adapters[name] = LoRAAdapter(
            self.in_features, self.out_features, rank, alpha, dropout
        )

    def set_active(self, name: str | None) -> None:
        self._mixture = None
        self.active = name

    def set_mixture(self, weights: dict[str, torch.Tensor] | None) -> None:
        self._mixture = weights
        self.active = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self._mixture is not None:
            for name, w in self._mixture.items():
                if name in self.adapters:
                    delta = self.adapters[name](x)
                    if isinstance(w, torch.Tensor) and w.ndim >= 1:
                        copies, rest = divmod(delta.shape[0], w.shape[0])
                        if copies > 1 and rest == 0:
                            # BiMamba stacks both directions along the batch,
                            # [x; reverse(x)], so per-sample weights repeat per copy.
                            w = w.repeat(copies)
                        w = w.view(w.shape[0], *([1] * (delta.ndim - 1)))
                    out = out + w * delta
        elif self.active is not None and self.active in self.adapters:
            out = out + self.adapters[self.active](x)
        return out


def _match(leaf: str, full: str, targets: list[str]) -> bool:
    """Match by exact leaf name (e.g. ``qkv``) or a dotted path fragment (``mixer.proj``)."""
    return leaf in targets or any("." in t and t in full for t in targets)


def inject_lora(model: nn.Module, target_modules: list[str]) -> list[str]:
    """Replace matching ``nn.Linear`` submodules with :class:`LoRALinear` in place.

    Returns the list of wrapped module paths. Matching is by *exact leaf name* (e.g.
    ``qkv``, ``gate_proj``, ``in_proj``) so ``proj`` targets only the attention output
    projection and not ``gate_proj``/``in_proj``; dotted targets (``mixer.proj``) match
    a path fragment for finer control.
    """
    wrapped: list[str] = []
    for name, module in list(model.named_modules()):
        if type(module).__module__.startswith("mamba_ssm"):
            # The fused mamba-ssm kernel reads ``in_proj.weight``/``out_proj.weight``
            # directly, so a wrapper would crash it or be silently bypassed.
            continue
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and _match(child_name, full, target_modules):
                setattr(module, child_name, LoRALinear(child))
                wrapped.append(full)
    return wrapped


def iter_lora(model: nn.Module):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module


def add_adapter(model: nn.Module, name: str, rank: int, alpha: float, dropout: float) -> None:
    for m in iter_lora(model):
        m.add_adapter(name, rank, alpha, dropout)


def set_active_adapter(model: nn.Module, name: str | None) -> None:
    for m in iter_lora(model):
        m.set_active(name)


def set_lora_mixture(model: nn.Module, weights: dict[str, torch.Tensor] | None) -> None:
    for m in iter_lora(model):
        m.set_mixture(weights)


def lora_parameters(model: nn.Module, adapter: str | None = None):
    """Yield trainable parameters of (a specific / the active) LoRA adapter(s)."""
    for m in iter_lora(model):
        for name, ada in m.adapters.items():
            if adapter is None or name == adapter:
                yield from ada.parameters()


def adapter_named_parameters(model: nn.Module, adapter: str) -> dict[str, nn.Parameter]:
    """Return ``{unique_path: param}`` for one adapter across all wrapped modules."""
    out: dict[str, nn.Parameter] = {}
    for i, m in enumerate(iter_lora(model)):
        if adapter in m.adapters:
            for pname, p in m.adapters[adapter].named_parameters():
                out[f"m{i}.{adapter}.{pname}"] = p
    return out


def freeze_base_model(model: nn.Module) -> None:
    """Freeze every non-LoRA parameter (adapters + any external heads stay trainable)."""
    lora_ids = {id(p) for m in iter_lora(model) for p in m.parameters()}
    # Re-enable only adapter params; base stays frozen.
    for m in iter_lora(model):
        for p in m.base.parameters():
            p.requires_grad_(False)
    for p in model.parameters():
        if id(p) not in lora_ids:
            p.requires_grad_(False)


def trainable_parameter_fraction(model: nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable / max(1, total)
