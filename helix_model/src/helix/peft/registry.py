"""Adapter registry and continual checkpoint persistence.

Tracks task order and the domain->adapter mapping used by known-domain routing, and
saves/loads the full continual state (all adapters, per-task heads and Fisher
snapshots) so a continual run can be resumed or served.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn

from helix.peft.lora import add_adapter, iter_lora


class AdapterRegistry:
    def __init__(self):
        self.task_order: list[str] = []
        self.domain_to_adapter: dict[str, str] = {}

    def register(
        self,
        task_name: str,
        domain: str | None = None,
        adapter_name: str | None = None,
    ) -> None:
        if task_name not in self.task_order:
            self.task_order.append(task_name)
        if domain is not None:
            self.domain_to_adapter[domain] = adapter_name or task_name

    def adapter_for_domain(self, domain: str | None) -> str | None:
        if domain is None:
            return None
        return self.domain_to_adapter.get(domain)

    def state_dict(self) -> dict:
        return {
            "task_order": list(self.task_order),
            "domain_to_adapter": dict(self.domain_to_adapter),
        }

    def load_state_dict(self, state: dict) -> None:
        self.task_order = list(state.get("task_order", []))
        self.domain_to_adapter = dict(state.get("domain_to_adapter", {}))


def collect_adapter_state(model: nn.Module) -> dict:
    """Serialise every LoRA adapter's weights, keyed by module index and adapter name."""
    state: dict[str, dict] = {}
    for i, m in enumerate(iter_lora(model)):
        for name, ada in m.adapters.items():
            state[f"m{i}.{name}"] = {k: v.detach().cpu() for k, v in ada.state_dict().items()}
    return state


def collect_adapter_specs(model: nn.Module) -> dict[str, dict[str, float | int]]:
    """Collect enough fixed-rank LoRA metadata to reconstruct adapter modules."""
    specs: dict[str, dict[str, float | int]] = {}
    for module in iter_lora(model):
        for name, adapter in module.adapters.items():
            specs.setdefault(
                name,
                {
                    "rank": adapter.rank,
                    "alpha": adapter.scaling * adapter.rank,
                    "dropout": adapter.dropout.p,
                },
            )
    return specs


def restore_adapter_state(model: nn.Module, payload: dict) -> None:
    """Recreate and load all adapters in a continual checkpoint."""
    modules = list(iter_lora(model))
    if not modules and payload.get("adapters"):
        raise ValueError("Cannot restore adapters before LoRA modules are injected")
    existing = set(modules[0].adapters) if modules else set()
    for name, spec in payload.get("adapter_specs", {}).items():
        if name not in existing:
            add_adapter(
                model,
                name,
                int(spec["rank"]),
                float(spec["alpha"]),
                float(spec["dropout"]),
            )
            existing.add(name)
    for key, state in payload.get("adapters", {}).items():
        module_key, adapter_name = key.split(".", 1)
        module_index = int(module_key.removeprefix("m"))
        if module_index >= len(modules) or adapter_name not in modules[module_index].adapters:
            raise ValueError(f"Adapter checkpoint entry cannot be restored: {key}")
        modules[module_index].adapters[adapter_name].load_state_dict(state)


def save_continual(
    path: str | Path,
    model: nn.Module,
    heads: Mapping[str, nn.Module],
    registry: AdapterRegistry,
    fisher_snapshots: list | None = None,
    *,
    router: nn.Module | None = None,
    replay_state: dict | None = None,
    learner_state: dict | None = None,
) -> None:
    payload = {
        "schema_version": 2,
        "adapters": collect_adapter_state(model),
        "adapter_specs": collect_adapter_specs(model),
        "heads": {
            name: {key: value.detach().cpu() for key, value in head.state_dict().items()}
            for name, head in heads.items()
        },
        "head_output_dims": {
            name: int(head.out_features)
            for name, head in heads.items()
            if isinstance(head, nn.Linear)
        },
        "registry": registry.state_dict(),
        "task_order": registry.task_order,
        "domain_to_adapter": registry.domain_to_adapter,
        "fisher_snapshots": fisher_snapshots or [],
        "router": (
            {
                "adapter_names": list(getattr(router, "adapter_names", [])),
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in router.state_dict().items()
                },
            }
            if router is not None
            else None
        ),
        "replay": replay_state,
        "learner": learner_state or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_continual(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
