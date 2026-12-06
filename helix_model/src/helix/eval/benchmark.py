"""Benchmark orchestration for GUE / Genomic Benchmarks style tasks.

Given prepared train/test datasets and an evaluation mode (frozen probe, LoRA
fine-tune, or full fine-tune), run the task and return metrics. Keeps the
validation-driven model selection separate from a one-shot final test (the caller
decides which split to pass).
"""

from __future__ import annotations

from typing import Any

from helix.config.schema import DataConfig, EvalConfig, PeftConfig
from helix.data.dataset import HelixDataset
from helix.eval.finetune import full_finetune, lora_finetune
from helix.eval.probing import linear_probe_sklearn, linear_probe_torch
from helix.model.helix import HelixModel


def run_benchmark_task(
    model: HelixModel,
    train_ds: HelixDataset,
    eval_ds: HelixDataset,
    n_classes: int,
    data_config: DataConfig,
    eval_config: EvalConfig,
    device,
    *,
    mode: str = "probe",
    peft_config: PeftConfig | None = None,
    steps: int = 300,
    lr: float | None = None,
    batch_size: int | None = None,
    seed: int = 0,
    return_predictions: bool = False,
) -> dict[str, float] | tuple[dict[str, float], list[dict[str, Any]]]:
    bs = batch_size or eval_config.batch_size
    if mode == "probe":
        return linear_probe_sklearn(model, train_ds, eval_ds, data_config, device,
                                    metrics=eval_config.metrics, batch_size=bs, seed=seed,
                                    return_predictions=return_predictions)
    if mode == "probe_torch":
        return linear_probe_torch(
            model, train_ds, eval_ds, n_classes, data_config, eval_config, device,
            return_predictions=return_predictions, seed=seed,
        )
    if mode == "lora":
        assert peft_config is not None, "lora mode needs a PeftConfig"
        return lora_finetune(model, train_ds, eval_ds, n_classes, peft_config, data_config,
                             eval_config, device, steps=steps, lr=lr or 1e-3, batch_size=bs,
                             return_predictions=return_predictions, seed=seed)
    if mode == "full":
        return full_finetune(model, train_ds, eval_ds, n_classes, data_config, eval_config,
                             device, steps=steps, lr=lr or 1e-4, batch_size=bs,
                             return_predictions=return_predictions, seed=seed)
    raise ValueError(f"Unknown benchmark mode: {mode}")
