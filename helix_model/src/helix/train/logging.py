"""Run management and metric logging.

Each run gets an immutable id and a ``results/runs/<run_id>/`` directory holding the
resolved config and metric streams (JSONL + CSV, always; TensorBoard and W&B when
enabled). Checkpoints live in a parallel ``checkpoints/<run_id>/`` linked by id.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from helix.config.loader import save_config
from helix.config.schema import HelixConfig
from helix.utils.env import EnvReport, validate_environment


def generate_run_id(profile: str) -> str:
    import random
    import string

    stamp = time.strftime("%Y%m%d-%H%M%S")
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"{profile}-{stamp}-{suffix}"


class RunManager:
    """Owns the on-disk layout and provenance for a single run."""

    def __init__(self, config: HelixConfig, base_dir: str | Path = "."):
        self.config = config
        self.base_dir = Path(base_dir)
        self.run_id = config.run.run_name or generate_run_id(config.profile)
        self.run_dir = self.base_dir / config.run.output_root / self.run_id
        self.ckpt_dir = self.base_dir / config.run.checkpoint_root / self.run_id
        for d in (self.run_dir, self.ckpt_dir):
            d.mkdir(parents=True, exist_ok=True)
        for sub in ("canonical", "predictions", "efficiency", "plots", "motifs", "tables"):
            (self.run_dir / sub).mkdir(exist_ok=True)

    def save_provenance(
        self,
        env: EnvReport | None = None,
        data_hashes: dict[str, str] | None = None,
    ) -> None:
        save_config(self.config, self.run_dir / "config.yaml")
        env = env or validate_environment()
        with (self.run_dir / "env.json").open("w", encoding="utf-8") as fh:
            json.dump(env.to_dict(), fh, indent=2)
        with (self.run_dir / "data_provenance.json").open("w", encoding="utf-8") as fh:
            json.dump(data_hashes or {}, fh, indent=2, sort_keys=True)


class MetricLogger:
    """Append-only metric logger: JSONL + CSV, optional TensorBoard + W&B."""

    def __init__(self, run: RunManager):
        self.run = run
        self.jsonl_path = run.run_dir / "metrics.jsonl"
        self.csv_path = run.run_dir / "metrics.csv"
        self._csv_fields: list[str] = []
        if self.csv_path.exists():
            # Resumed run: keep the existing header so earlier rows stay writable.
            with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
                self._csv_fields = list(csv.DictReader(fh).fieldnames or [])
        self._tb: Any = None
        self._wandb: Any = None
        cfg = run.config.run
        if cfg.tensorboard:
            self._init_tensorboard()
        if cfg.wandb:
            self._init_wandb()

    def _init_tensorboard(self) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=str(self.run.run_dir / "tb"))
        except Exception:
            self._tb = None

    def _init_wandb(self) -> None:  # pragma: no cover - optional
        try:
            import wandb

            self._wandb = wandb.init(
                project=self.run.config.run.wandb_project,
                name=self.run.run_id,
                config=self.run.config.to_dict(),
                dir=str(self.run.run_dir),
            )
        except Exception:
            self._wandb = None

    def log(self, metrics: dict[str, Any], step: int, phase: str = "train") -> None:
        record = {"step": step, "phase": phase, "time": time.time(), **metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        self._append_csv(record)
        if self._tb is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._tb.add_scalar(f"{phase}/{k}", v, step)
        if self._wandb is not None:  # pragma: no cover
            self._wandb.log({f"{phase}/{k}": v for k, v in metrics.items()}, step=step)

    def _append_csv(self, record: dict[str, Any]) -> None:
        new_keys = [k for k in record if k not in self._csv_fields]
        if new_keys and self.csv_path.exists():
            # Schema grew (rare: first train/val logs) -> rewrite with the wider header.
            with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self._csv_fields.extend(new_keys)
            with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._csv_fields)
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
                writer.writerow({k: record.get(k, "") for k in self._csv_fields})
            return
        # Common path: append a single row (O(1)).
        self._csv_fields.extend(new_keys)
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self._csv_fields)
            if write_header:
                writer.writeheader()
            writer.writerow({k: record.get(k, "") for k in self._csv_fields})

    def close(self) -> None:
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:  # pragma: no cover
            self._wandb.finish()
