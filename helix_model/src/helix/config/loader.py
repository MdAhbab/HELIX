"""Load, merge and persist HELIX configurations.

Profiles live in ``configs/*.yaml`` and may inherit from one another via an
``extends: <name>`` key (deep-merged, child wins). ``load_config`` accepts either a
bare profile name (resolved against the configs directory) or an explicit path, and
returns a fully typed :class:`HelixConfig`. The resolved config is what gets written
into every run directory.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from helix.config.schema import HelixConfig

# Default configs directory: <package_root>/../../configs relative to installed src,
# but we also honour an explicit path. Resolved lazily so tests can point elsewhere.
_DEFAULT_CONFIG_DIRS: list[Path] = []


def _candidate_config_dirs() -> list[Path]:
    """Directories searched for ``<name>.yaml`` when a bare profile name is given."""
    dirs: list[Path] = list(_DEFAULT_CONFIG_DIRS)
    # Walk up from this file to find a sibling ``configs`` directory (repo layout:
    # helix_model/src/helix/config/loader.py -> helix_model/configs).
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "configs"
        if candidate.is_dir():
            dirs.append(candidate)
            break
    dirs.append(Path.cwd() / "configs")
    return dirs


def _resolve_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix in {".yaml", ".yml"} and p.exists():
        return p.resolve()
    # Treat as a bare profile name.
    stem = p.stem if p.suffix else str(name_or_path)
    for d in _candidate_config_dirs():
        for ext in (".yaml", ".yml"):
            candidate = d / f"{stem}{ext}"
            if candidate.exists():
                return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve config '{name_or_path}'. Searched: "
        + ", ".join(str(d) for d in _candidate_config_dirs())
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a mapping at top level.")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (override wins).

    Lists are replaced wholesale, not concatenated, so a profile can fully redefine
    e.g. the curriculum. Mappings merge key-by-key.
    """
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _resolve_extends(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load a YAML file and recursively fold in any ``extends`` parents."""
    seen = _seen or set()
    if path in seen:
        raise ValueError(f"Circular 'extends' detected at {path}")
    seen.add(path)

    raw = _load_yaml(path)
    parent_name = raw.pop("extends", None)
    if parent_name is None:
        return raw
    parent_path = _resolve_path(parent_name)
    parent = _resolve_extends(parent_path, seen)
    return deep_merge(parent, raw)


def load_config(
    name_or_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> HelixConfig:
    """Resolve a profile (with inheritance) and optional runtime overrides.

    Parameters
    ----------
    name_or_path:
        A profile name (e.g. ``"tiny"``) or a path to a YAML file.
    overrides:
        A nested dict deep-merged last, e.g. ``{"train": {"max_steps": 5}}``.
    """
    path = _resolve_path(name_or_path)
    merged = _resolve_extends(path)
    if overrides:
        merged = deep_merge(merged, overrides)
    config = HelixConfig.from_dict(merged)
    _validate_config(config)
    return config


def _validate_config(config: HelixConfig) -> None:
    """Reject advertised settings that do not yet have a faithful implementation."""
    sched = config.train.scheduler
    if sched.name.lower() not in {"cosine", "linear", "constant", "wsd"}:
        raise ValueError("train.scheduler.name must be one of: cosine, linear, constant, wsd")
    if sched.name.lower() == "wsd":
        total = sum(s.steps for s in config.curriculum) if config.curriculum else config.train.max_steps
        if sched.decay_steps < 1 or not 0.0 < sched.peak_ratio <= 1.0 or sched.restart_step < 0:
            raise ValueError("wsd scheduler: decay_steps >= 1, 0 < peak_ratio <= 1, restart_step >= 0")
        if sched.restart_step + max(0, sched.rewarm_steps) > total - sched.decay_steps:
            raise ValueError(
                f"wsd scheduler: restart_step + rewarm_steps ({sched.restart_step} + {sched.rewarm_steps}) "
                f"must not pass the decay start ({total} - {sched.decay_steps})"
            )
    if config.model.tokenizer.two_stage:
        raise ValueError(
            "tokenizer.two_stage is not implemented. Use one-stage dynamic chunking."
        )
    if config.model.backbone.rc_equivariant:
        raise ValueError(
            "backbone.rc_equivariant is not implemented faithfully. "
            "Use reverse-complement augmentation and lambda_rc instead."
        )
    if config.peft.mode not in {"isolated", "shared", "routed"}:
        raise ValueError("peft.mode must be one of: isolated, shared, routed")
    if config.peft.router not in {"known", "learned"}:
        raise ValueError("peft.router must be either known or learned")
    if config.model.backbone.attn_window < 0:
        raise ValueError("backbone.attn_window must be non-negative")
    if config.model.backbone.attn_query_chunk_size < 1:
        raise ValueError("backbone.attn_query_chunk_size must be at least 1")
    if config.model.backbone.ssm_portable_scan not in {"chunked", "ssd"}:
        raise ValueError("backbone.ssm_portable_scan must be chunked or ssd")
    if config.model.backbone.norm_type not in {"layernorm", "rmsnorm"}:
        raise ValueError("backbone.norm_type must be layernorm or rmsnorm")
    if config.model.backbone.layer_scale_init < 0.0:
        raise ValueError("backbone.layer_scale_init must be non-negative")
    if config.model.tokenizer.max_intra_segment_pos < 1:
        raise ValueError("tokenizer.max_intra_segment_pos must be at least 1")
    if config.model.motif_module.segment_context_mode not in {"mean", "max_mean_film"}:
        raise ValueError("motif_module.segment_context_mode must be mean or max_mean_film")
    if config.model.local_refiner_layers < 0:
        raise ValueError("model.local_refiner_layers must be non-negative")
    if config.model.local_refiner_kernel < 1 or config.model.local_refiner_kernel % 2 == 0:
        raise ValueError("model.local_refiner_kernel must be a positive odd integer")
    loss, heads = config.loss, config.model.heads
    if loss.lambda_jepa > 0 and not heads.latent_predictor:
        raise ValueError("loss.lambda_jepa needs model.heads.latent_predictor: true")
    if loss.lambda_region > 0 and heads.region_classes <= 0:
        raise ValueError("loss.lambda_region needs model.heads.region_classes > 0")
    if loss.sigreg_knots < 2 or loss.sigreg_slices < 1 or loss.sigreg_t_max <= 0:
        raise ValueError("SIGReg needs sigreg_knots >= 2, sigreg_slices >= 1, sigreg_t_max > 0")
    if not 0.0 <= loss.jepa_global_weight <= 1.0:
        raise ValueError("loss.jepa_global_weight must be in [0, 1]")
    if config.peft.mode != "routed" and config.peft.router == "learned":
        raise ValueError("peft.router=learned is only active in routed mode")
    if config.peft.mode == "shared" and config.peft.orthogonality_lambda > 0:
        raise ValueError("peft.orthogonality_lambda applies only to expert modes")
    if config.peft.mode != "shared" and (
        config.peft.ewc_lambda > 0
        or config.peft.replay_buffer_size > 0
        or config.peft.replay_batch > 0
    ):
        raise ValueError("EWC and replay are only active in shared continual mode")


def save_config(config: HelixConfig, path: str | Path) -> None:
    """Write a resolved config to YAML (the canonical run-provenance artifact)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False, default_flow_style=False)
