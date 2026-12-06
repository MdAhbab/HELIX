"""HELIX command-line interface.

Verbs (each maps to a step of the reproducible workflow)::

    helix env
    helix prepare      --source synthetic|gue|genomic_benchmarks|rfam|beacon|nt
    helix train        --config tiny --data PATH | --synthetic
    helix validate     --config tiny --run-name NAME --data PATH [--tag best]
    helix final-test   --config tiny --run-name NAME --data PATH [--tag best]
    helix benchmark    --run-name NAME --data PATH [--seeds 0 1 2]
    helix compression-sweep --run-name NAME --data PATH --thresholds 0.3 0.5 0.7 [--ratios 4 8]
    helix boundary-align --run-name NAME --fasta FA --annotation GTF | --data JSONL
    helix loso        --run-name NAME --data PATH [--seeds 0 1 2]
    helix continual    --run-name NAME --data PATH | --synthetic
    helix motif-validate --run-name NAME --data PATH [--condition random_filter_control]
    helix classical-baseline --data PATH --models logistic svm [--seeds 0 1 2]
    helix ablation-configs --config research_16gb
    helix result-tables --input RUN_DIR --matrix-group tokenization

`benchmark`, `compression-sweep`, `loso` and `classical-baseline` take
`--test-protocol {official,dedup,both}` (default both): the official split is flagged
leaky when it shares exact sequences with train, and `<split>_dedup` is the same split
without those rows (see helix/eval/dedup.py).

Model-selection (`validate`) is deliberately separate from the one-shot `final-test`.
Real data is the default. ``--synthetic`` or ``--source synthetic`` must be passed
explicitly. Evaluation refuses a checkpoint whose dataset hashes do not match.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any

import torch

from helix.build import build_model, build_run_data, prepare_run, prepare_synthetic_corpus
from helix.config.loader import load_config
from helix.config.schema import HelixConfig
from helix.data.adapters import NT_TASKS
from helix.data.manifest import data_provenance_hashes, records_sha256, sha256_file
from helix.eval.dedup import (
    TEST_PROTOCOLS,
    apply_test_protocol,
    dedup_dataset,
    dedup_report,
    dedup_split_name,
    has_function_labels,
    leak_warning,
    protocol_provenance,
)
from helix.eval.results import write_canonical_result
from helix.losses.composite import compute_composite_loss, terms_to_floats
from helix.losses.mlm import mlm_accuracy
from helix.train.checkpoint import CheckpointManager
from helix.utils.env import autocast_context, resolve_device, validate_environment


# ------------------------------------------------------------------ helpers -----
def _emit_positive(config: HelixConfig) -> bool:
    return (
        config.loss.lambda_nce > 0
        or config.loss.lambda_supcon > 0
        or config.loss.lambda_vicreg > 0
    )


def _run_dir(config: HelixConfig, base_dir: Path, run_name: str) -> Path:
    return base_dir / config.run.output_root / run_name


def _result_name(task: str, name: str) -> str:
    """Prefix a result name with its task (``<task>__<name>``).

    Several tasks are evaluated into one run directory, so a name made only of
    condition, mode, split and seed would let each task overwrite the previous task's
    canonical JSON, predictions, efficiency trace and per-seed table. The canonical
    schema is unchanged; the task is also recorded in its ``task`` field.
    """
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", task).strip("_") or "task"
    return f"{tag}__{name}"


def _load_run_config(base_dir: Path, run_name: str, fallback: HelixConfig) -> HelixConfig:
    cfg_path = _run_dir(fallback, base_dir, run_name) / "config.yaml"
    if cfg_path.exists():
        return load_config(cfg_path)
    return fallback


def _set_continual_mode(config: HelixConfig, mode: str) -> None:
    """Apply the matched ``peft_<mode>`` recipe so every mode passes validation.

    The base profile is configured for one mode (research_16gb: routed + learned
    router). Switching only ``peft.mode`` would leave settings that are invalid for
    the other modes, so the experiment-matrix recipe is applied as a whole.
    """
    from helix.eval.ablations import ABLATIONS

    for key, value in ABLATIONS[f"peft_{mode}"]["peft"].items():
        setattr(config.peft, key, value)


def _data_hashes(data_path, records=None) -> dict[str, str]:
    if data_path is None:
        return {"in_memory_records": records_sha256(records)} if records is not None else {}
    return data_provenance_hashes(data_path)


def _load_checkpoint(cfg: HelixConfig, base_dir: Path, run_name: str, tag: str):
    """Build the run's model, load checkpoint ``tag`` and restore its metadata.

    The PWM bank is not re-primed from motif files (the weights come from the
    checkpoint); the filter origins of a database-primed bank are read back from the
    checkpoint metadata so ``motif-export`` can name them.
    """
    model = build_model(cfg, initialize_motifs=False)
    ckpt = CheckpointManager(base_dir / cfg.run.checkpoint_root / run_name)
    device = resolve_device(cfg.device)
    if not ckpt.exists(tag):
        raise FileNotFoundError(
            f"Checkpoint '{tag}' not found for run '{run_name}' in {ckpt.ckpt_dir}"
        )
    payload = ckpt.load_payload(tag, map_location=str(device))
    model.load_state_dict(payload["model"])
    model.motif_module.filter_sources = (payload.get("extra") or {}).get("motif_init")
    model.to(device)
    return model, payload, device, ckpt.ckpt_dir / f"{tag}.pt"


def _load_trained(
    config: HelixConfig,
    base_dir: Path,
    run_name: str,
    data_path,
    tag: str,
    *,
    synthetic: bool = False,
    require_data_match: bool = True,
    apply_masking: bool = True,
):
    """Rebuild a run's model and data and load a checkpoint.

    ``apply_masking`` keeps MLM span masking for validation/final-test. Downstream
    workflows pass ``False`` so probes, fine-tuning, and motif scoring see clean input.
    The training split is augmented (random crop, reverse complement) only when
    ``eval.train_augmentation`` is set; by default it is built like the test split.
    """
    cfg = _load_run_config(base_dir, run_name, config)
    cfg.run.run_name = run_name
    data = build_run_data(
        cfg,
        data_path,
        emit_positive=False,  # evaluation never runs the positive-view forward pass
        synthetic=synthetic,
        apply_masking=apply_masking,
        augment_train=cfg.eval.train_augmentation,
        # include_modalities filters the run's own (pre-training) data only; downstream
        # tasks, the require_data_match=False callers, keep every record.
        filter_modalities=require_data_match,
    )
    model, payload, device, checkpoint_path = _load_checkpoint(cfg, base_dir, run_name, tag)
    expected_hashes = payload.get("manifest_hashes", {})
    evaluation_hashes = _data_hashes(data_path, data.records)
    if not expected_hashes:
        raise ValueError("Checkpoint has no dataset provenance hashes and cannot be evaluated")
    if require_data_match and expected_hashes != evaluation_hashes:
        raise ValueError(
            f"Evaluation data provenance mismatch: checkpoint={expected_hashes}, "
            f"loaded={evaluation_hashes}"
        )
    provenance = {
        "run_id": run_name,
        "checkpoint_tag": tag,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "data_hashes": evaluation_hashes,
        "checkpoint_data_hashes": expected_hashes,
        "evaluation_data_hashes": evaluation_hashes,
        "checkpoint_data_match_required": require_data_match,
    }
    return cfg, model, data, device, provenance


@torch.no_grad()
def _evaluate_split(cfg, model, dataset, device) -> tuple[dict, list[dict]]:
    from helix.data.collate import Collator

    model.eval()
    collator = Collator(cfg.data.pad_to_multiple)
    bs = cfg.eval.batch_size
    totals: dict[str, Any] = {}
    accs, count = [], 0
    predictions: list[dict] = []
    for start in range(0, len(dataset), bs):
        host_batch = collator([dataset[i] for i in range(start, min(start + bs, len(dataset)))])
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in host_batch.items()
        }
        batch["host"] = host_batch  # label-only loss bookkeeping reads the CPU copies
        # Training dtype on CUDA; CPU evaluation stays in fp32.
        with autocast_context(device, cfg.dtype, cuda_only=True):
            out = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch.get("modality"),
                batch.get("strand"),
                batch.get("aux_tracks"),
            )
            lo = compute_composite_loss(
                out, batch, cfg.loss, target_compression=cfg.model.tokenizer.target_compression
            )
        for k, v in lo.terms.items():
            totals[k] = totals.get(k, 0.0) + v
        if out.mlm_logits is not None:
            accs.append(mlm_accuracy(out.mlm_logits, batch["labels"]))
            predicted = out.mlm_logits.argmax(dim=-1)
            masked = batch["labels"].ne(-100)
            for index, record_id in enumerate(batch["record_ids"]):
                n_masked = int(masked[index].sum().item())
                n_correct = int(
                    (
                        predicted[index][masked[index]]
                        == batch["labels"][index][masked[index]]
                    ).sum().item()
                )
                predictions.append(
                    {
                        "record_id": record_id,
                        "source_split": batch["source_splits"][index],
                        "ortholog_group": batch["ortholog_groups"][index],
                        "masked_bases": n_masked,
                        "correct_masked_bases": n_correct,
                        "mlm_accuracy": n_correct / n_masked if n_masked else 0.0,
                    }
                )
        count += 1
    if count == 0:
        return {}, []
    metrics = terms_to_floats({k: v / count for k, v in totals.items()})
    if accs:
        metrics["mlm_accuracy"] = sum(accs) / len(accs)
    return metrics, predictions


def _write_evaluation(
    cfg: HelixConfig,
    base_dir: Path,
    run_name: str,
    name: str,
    *,
    workflow: str,
    task: str,
    split: str,
    seed: int,
    condition: str,
    metrics: dict,
    predictions: list[dict],
    provenance: dict,
    efficiency_trace: list[dict] | None = None,
) -> Path:
    enriched_provenance = {
        **provenance,
        "split": split,
        "matched_compute": {
            "max_steps": cfg.train.max_steps,
            "batch_size": cfg.train.batch_size,
            "grad_accum_steps": cfg.train.grad_accum_steps,
            "eval_batch_size": cfg.eval.batch_size,
            "seed": int(seed),
        },
    }
    return write_canonical_result(
        _run_dir(cfg, base_dir, run_name),
        name,
        run_id=run_name,
        workflow=workflow,
        task=task,
        split=split,
        seed=seed,
        condition=condition,
        metrics=metrics,
        predictions=predictions,
        efficiency_trace=efficiency_trace,
        provenance=enriched_provenance,
        config=cfg.to_dict(),
    )


def _efficiency(cfg, model, dataset, device):
    from helix.eval.efficiency import measure_efficiency

    if len(dataset) == 0:
        raise ValueError("Efficiency measurement requires a non-empty dataset")
    return measure_efficiency(
        model,
        dataset,
        cfg.data,
        device,
        batch_size=min(cfg.eval.batch_size, len(dataset)),
        return_trace=True,
    )


def _add_protocol_args(parser: argparse.ArgumentParser) -> None:
    """``--test-protocol`` and ``--dedup-reverse-complement`` (deduplicated-test protocol)."""
    parser.add_argument(
        "--test-protocol", choices=list(TEST_PROTOCOLS), default="both",
        help="official: the benchmark's own split, flagged leaky when it shares exact "
        "sequences with train; dedup: that split without the rows whose sequence occurs "
        "in train (split name <split>_dedup); both: one scoring pass, two records",
    )
    parser.add_argument(
        "--dedup-reverse-complement", action="store_true",
        help="also treat a row whose reverse complement occurs in train as a duplicate "
        "(default: forward-strand exact match on upper-case, U->T sequences only)",
    )


def _skip_without_labels(task: str, records) -> bool:
    """Print a skip notice and return True for a task without function labels.

    Per-base tasks (BEACON secondary_structure) have only per-position structure, so
    there is no class to fit or score. Skipping keeps a loop over every prepared file
    from failing on them.
    """
    if has_function_labels(records):
        return False
    print(
        f"[skip] {task}: no record has a function_label (a per-base task, e.g. BEACON "
        "secondary_structure); nothing to score, no result written"
    )
    return True


def _round_metrics(metrics: dict) -> dict[str, Any]:
    rounded: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            rounded[key] = round(value, 4)
        elif isinstance(value, dict):
            rounded[key] = _round_metrics(value)
        else:
            rounded[key] = value
    return rounded


# ------------------------------------------------------------------ commands ----
def cmd_env(args) -> None:
    report = validate_environment()
    print(report.summary())
    print(json.dumps(report.to_dict(), indent=2))


def cmd_prepare(args) -> None:
    config = load_config(args.config)
    if args.source == "synthetic":
        _, manifest = prepare_synthetic_corpus(config, args.out)
    elif args.source == "gue":
        from helix.data.adapters import download_gue, prepare_gue

        manifest = (
            prepare_gue(
                args.task,
                args.input,
                out_dir=args.out,
                source_split=args.source_split,
            )
            if args.input
            else download_gue(args.task, out_dir=args.out)
        )
    elif args.source == "genomic_benchmarks":
        from helix.data.adapters import (
            download_genomic_benchmark,
            prepare_genomic_benchmark,
        )

        manifest = (
            prepare_genomic_benchmark(
                args.task,
                args.input,
                out_dir=args.out,
                source_split=args.source_split,
            )
            if args.input
            else download_genomic_benchmark(args.task, out_dir=args.out)
        )
    elif args.source == "beacon":
        from helix.data.adapters import download_beacon, prepare_beacon

        manifest = (
            prepare_beacon(
                args.task,
                args.input,
                out_dir=args.out,
                source_split=args.source_split,
            )
            if args.input
            else download_beacon(args.task, out_dir=args.out)
        )
    elif args.source == "nt":
        from helix.data.adapters import prepare_nt

        manifest = prepare_nt(
            args.task, args.out, input_path=args.input, source_split=args.source_split
        )
    else:
        from helix.data.adapters import prepare_rfam_families, prepare_rfam_family

        families = [part.strip() for part in args.task.split(",") if part.strip()]
        cap = args.rfam_max_per_family or None
        if len(families) > 1:
            if args.input:
                raise ValueError(
                    "Multiple Rfam families are prepared from data/raw or download, "
                    "not from a single --input file"
                )
            manifest = prepare_rfam_families(
                families, out_dir=args.out, download=True, max_per_family=cap
            )
        else:
            manifest = prepare_rfam_family(
                args.task,
                out_dir=args.out,
                download=args.input is None,
                source_path=args.input,
                max_per_family=cap,
            )
    print(f"Prepared {manifest.n_records} records for {manifest.name}")
    print(f"Content sha256: {manifest.content_sha256}")


def cmd_train(args) -> None:
    from helix.train.trainer import Trainer

    config = load_config(args.config)
    if config.device.lower().startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"Config '{args.config}' requests device={config.device}, but PyTorch cannot "
            "see a CUDA GPU. Fix the driver/PyTorch install instead of training on CPU."
        )
    if args.steps:
        config.train.max_steps = args.steps
        config.curriculum = []
    if args.run_name:
        config.run.run_name = args.run_name
    base_dir = Path(args.base_dir)
    model, data = prepare_run(
        config,
        args.data,
        emit_positive=_emit_positive(config),
        synthetic=args.synthetic,
    )
    trainer = Trainer(
        config,
        model,
        data.train,
        data.val,
        base_dir=base_dir,
        manifest_hashes=_data_hashes(args.data, data.records),
    )
    if not args.run_name:
        config.run.run_name = trainer.run.run_id
    state = trainer.fit(resume=args.resume, until_step=args.until_step)
    print(f"[train] run={trainer.run.run_id} step={state.step} tokens={state.tokens_seen} "
          f"best={state.best_metric}")
    print(f"[train] artifacts: {trainer.run.run_dir}")


def cmd_validate(args) -> None:
    config = load_config(args.config)
    cfg, model, data, device, provenance = _load_trained(
        config,
        Path(args.base_dir),
        args.run_name,
        args.data,
        args.tag,
        synthetic=args.synthetic,
    )
    if not len(data.val):
        raise ValueError("Validation requires a non-empty validation split")
    metrics, predictions = _evaluate_split(cfg, model, data.val, device)
    efficiency, trace = _efficiency(cfg, model, data.val, device)
    metrics["efficiency"] = efficiency
    print("[validate]", json.dumps(_round_metrics(metrics)))
    _write_evaluation(
        cfg,
        Path(args.base_dir),
        args.run_name,
        "validation",
        workflow="validation",
        task=Path(args.data).stem if args.data else "synthetic",
        split="validation",
        seed=cfg.seed,
        condition="full",
        metrics=metrics,
        predictions=predictions,
        provenance=provenance,
        efficiency_trace=trace,
    )


def cmd_final_test(args) -> None:
    config = load_config(args.config)
    cfg, model, data, device, provenance = _load_trained(
        config,
        Path(args.base_dir),
        args.run_name,
        args.data,
        args.tag,
        synthetic=args.synthetic,
    )
    if not len(data.test):
        raise ValueError("Final testing requires a non-empty test split")
    metrics, predictions = _evaluate_split(cfg, model, data.test, device)
    efficiency, trace = _efficiency(cfg, model, data.test, device)
    metrics["efficiency"] = efficiency
    print("[final-test]", json.dumps(_round_metrics(metrics)))
    _write_evaluation(
        cfg,
        Path(args.base_dir),
        args.run_name,
        "final_test",
        workflow="final_test",
        task=Path(args.data).stem if args.data else "synthetic",
        split="test",
        seed=cfg.seed,
        condition="full",
        metrics=metrics,
        predictions=predictions,
        provenance=provenance,
        efficiency_trace=trace,
    )


def cmd_motif_export(args) -> None:
    from helix.interpret.export import export_motifs

    config = load_config(args.config)
    cfg, model, data, device, _ = _load_trained(
        config,
        Path(args.base_dir),
        args.run_name,
        args.data,
        args.tag,
        synthetic=args.synthetic,
        apply_masking=False,
    )
    out = Path(args.out) if args.out else _run_dir(cfg, Path(args.base_dir), args.run_name) / "motifs"
    summary = export_motifs(model, data.train, out, cfg.data, device, max_examples=args.max_examples)
    print(f"[motif-export] {summary['n_filters']} filters, "
          f"{summary['n_seqlet_motifs']} seqlet motifs -> {out}")


def cmd_continual(args) -> None:
    from helix.data.pipeline import build_datasets
    from helix.peft.continual import ContinualLearner, TaskSpec

    config = load_config(args.config)
    _set_continual_mode(config, args.mode)
    if args.synthetic:
        model, data = prepare_run(config, None, emit_positive=False, synthetic=True)
        device = resolve_device(config.device)
        run_name = args.run_name or f"synthetic-continual-{args.mode}"
        config.run.run_name = run_name
        provenance = {
            "run_id": run_name,
            "checkpoint_tag": None,
            "checkpoint_sha256": None,
            "data_hashes": _data_hashes(None, data.records),
        }
    else:
        if not args.run_name or not args.data:
            raise ValueError(
                "Continual evaluation requires --run-name and --data; use "
                "--synthetic explicitly for the smoke workflow"
            )
        config, model, data, device, provenance = _load_trained(
            config,
            Path(args.base_dir),
            args.run_name,
            args.data,
            args.tag,
            require_data_match=False,
            apply_masking=False,
        )
        _set_continual_mode(config, args.mode)
        run_name = args.run_name
    learner = ContinualLearner(
        model, config.peft, config.data, device=device, seed=config.seed
    )
    tasks = []
    if args.synthetic:
        from helix.data.synthetic import SyntheticSpec, generate_synthetic_records

        for task_index in range(args.tasks):
            records = generate_synthetic_records(
                SyntheticSpec(
                    n_records=96,
                    n_motif_types=config.model.heads.motif_presence_dim,
                    n_species=2,
                    n_functions=3,
                    seed=1000 + task_index,
                )
            )
            train, _, test = build_datasets(
                records,
                config.data,
                seed=task_index,
                emit_positive=False,
                n_motif_types=config.model.heads.motif_presence_dim,
                apply_masking=False,
            )
            train.augment = config.eval.train_augmentation
            tasks.append(
                TaskSpec(
                    f"task{task_index}",
                    train,
                    test if len(test) else train,
                    n_classes=3,
                    domain=f"domain{task_index}",
                )
            )
    else:
        grouped: dict[str, list] = {}
        for record in data.records:
            value = getattr(record, args.task_field)
            # Unlabeled rows cannot be scored and would otherwise train as class 0.
            if value is not None and record.function_label is not None:
                grouped.setdefault(str(value), []).append(record)
        for task_index, (domain, records) in enumerate(sorted(grouped.items())):
            if len(tasks) >= args.tasks:
                break
            labels = {record.function_label for record in records if record.function_label is not None}
            if len(labels) < 2:
                continue
            task_config = copy.deepcopy(config.data)
            if any(record.ortholog_group for record in records):
                task_config.split_group_key = "homology"
            elif any(record.chrom for record in records):
                task_config.split_group_key = "chromosome"
            elif not any(record.meta.get("source_split") for record in records):
                raise ValueError(
                    f"Continual task {domain!r} has neither official splits nor "
                    "homology/chromosome grouping metadata"
                )
            train, _, test = build_datasets(
                records,
                task_config,
                seed=config.seed + task_index,
                emit_positive=False,
                n_motif_types=data.n_motif_types,
                apply_masking=False,
            )
            train.augment = config.eval.train_augmentation
            if len(train) and len(test):
                tasks.append(
                    TaskSpec(
                        f"{args.task_field}:{domain}",
                        train,
                        test,
                        n_classes=len(labels),
                        domain=domain,
                    )
                )
        if len(tasks) < 2:
            raise ValueError("Continual evaluation requires at least two usable tasks")
    result = learner.run(tasks, steps=args.steps, batch_size=8)
    observations = [
        {
            "after_task_index": row,
            "evaluated_task_index": column,
            "accuracy": float(result.task_matrix[row, column]),
        }
        for row in range(result.task_matrix.shape[0])
        for column in range(result.task_matrix.shape[1])
    ]
    metrics = {
        **result.metrics,
        "task_matrix": result.task_matrix.tolist(),
        "n_tasks": len(tasks),
    }
    efficiency_dataset = data.test if len(data.test) else data.train
    efficiency, trace = _efficiency(config, model, efficiency_dataset, device)
    metrics["efficiency"] = efficiency
    dataset_tag = Path(args.data).stem if args.data and not args.synthetic else "synthetic"
    name = _result_name(dataset_tag, f"continual_{args.mode}_seed{config.seed}")
    _write_evaluation(
        config,
        Path(args.base_dir),
        run_name,
        name,
        workflow="continual",
        task=args.task_field if not args.synthetic else "synthetic_stream",
        split="continual_stream",
        seed=config.seed,
        condition=f"peft_{args.mode}",
        metrics=metrics,
        predictions=observations,
        provenance=provenance,
        efficiency_trace=trace,
    )
    print("[continual] R matrix:\n", result.task_matrix)
    print("[continual] metrics:", json.dumps({k: round(v, 4) for k, v in result.metrics.items()}))


def _with_predictions(result: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError("Expected metrics and predictions from the evaluation call")
    metrics, predictions = result
    return metrics, predictions


def _fmt(metrics: dict) -> str:
    return json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})


def cmd_eval(args) -> None:
    config = load_config(args.config)
    cfg, model, data, device, provenance = _load_trained(
        config,
        Path(args.base_dir),
        args.run_name,
        args.data,
        args.tag,
        synthetic=args.synthetic,
        require_data_match=False,
        apply_masking=False,
    )
    if not len(data.test):
        raise ValueError("Evaluation requires a non-empty test split")
    metrics: dict[str, Any]
    predictions: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    if args.mode == "efficiency":
        from helix.eval.efficiency import compare_tokenization, measure_efficiency

        efficiency, trace = measure_efficiency(
            model,
            data.test,
            cfg.data,
            device,
            batch_size=cfg.eval.batch_size,
            return_trace=True,
        )
        tokenization = compare_tokenization(
            model, data.test, cfg.data, device, batch_size=cfg.eval.batch_size
        )
        metrics = {"efficiency": efficiency, "tokenization": tokenization}
        predictions = [
            {
                "record_id": record.record_id or f"idx{index}",
                "source_split": record.meta.get("source_split"),
            }
            for index, record in enumerate(data.test.records)
        ]
    elif args.mode == "lora":
        from helix.eval.finetune import lora_finetune

        n_classes = max(2, data.train.num_functions)
        metrics, predictions = _with_predictions(lora_finetune(
            model, data.train, data.test, n_classes, cfg.peft, cfg.data, cfg.eval,
            device, steps=args.steps, return_predictions=True, seed=cfg.seed,
        ))
        trace = []
    else:  # probe
        from helix.eval.probing import linear_probe_sklearn

        metrics, predictions = _with_predictions(linear_probe_sklearn(
            model,
            data.train,
            data.test,
            cfg.data,
            device,
            metrics=cfg.eval.metrics,
            batch_size=cfg.eval.batch_size,
            seed=cfg.seed,
            return_predictions=True,
        ))
        trace = []
    task = Path(args.data).stem if args.data else "synthetic"
    name = _result_name(task, f"eval_{args.mode}_seed{cfg.seed}")
    _write_evaluation(
        cfg,
        Path(args.base_dir),
        args.run_name,
        name,
        workflow="eval",
        task=task,
        split="test",
        seed=cfg.seed,
        condition=args.mode,
        metrics=metrics,
        predictions=predictions,
        provenance=provenance,
        efficiency_trace=trace,
    )
    print(f"[{name}]", _fmt(metrics))


def cmd_benchmark(args) -> None:
    from helix.eval.benchmark import run_benchmark_task
    from helix.eval.efficiency import measure_efficiency
    from helix.utils.seeding import seed_everything

    config = load_config(args.config)
    for seed in args.seeds:
        cfg, model, data, device, provenance = _load_trained(
            copy.deepcopy(config),
            Path(args.base_dir),
            args.run_name,
            args.data,
            args.tag,
            require_data_match=False,
            apply_masking=False,
        )
        task = args.task or Path(args.data).stem
        if _skip_without_labels(task, data.records):
            return
        seed_everything(seed, deterministic=cfg.deterministic)
        for dataset in (data.train, data.val, data.test):
            dataset.base_seed = seed
        evaluation = data.val if args.split == "validation" else data.test
        if not len(evaluation):
            raise ValueError(f"Prepared dataset has no {args.split} split")
        # The head is trained once and the evaluation split scored once. The
        # deduplicated split is a subset of it, so its metrics are recomputed from the
        # same predictions (no second training or forward pass).
        metrics, predictions = _with_predictions(run_benchmark_task(
            model,
            data.train,
            evaluation,
            max(2, data.train.num_functions),
            cfg.data,
            cfg.eval,
            device,
            mode=args.mode,
            peft_config=cfg.peft,
            steps=args.steps,
            seed=seed,
            return_predictions=True,
        ))
        efficiency, trace = measure_efficiency(
            model,
            evaluation,
            cfg.data,
            device,
            batch_size=cfg.eval.batch_size,
            return_trace=True,
        )
        for variant in apply_test_protocol(
            args.test_protocol,
            args.split,
            data.train.records,
            evaluation.records,
            metrics,
            predictions,
            metric_names=cfg.eval.metrics,
            reverse_complement=args.dedup_reverse_complement,
            task=task,
        ):
            variant.metrics["efficiency"] = efficiency
            name = _result_name(
                task, f"benchmark_{args.condition}_{args.mode}_{variant.split}_seed{seed}"
            )
            _write_evaluation(
                cfg,
                Path(args.base_dir),
                args.run_name,
                name,
                workflow="benchmark",
                task=task,
                split=variant.split,
                seed=seed,
                condition=args.condition,
                metrics=variant.metrics,
                predictions=variant.predictions,
                provenance={
                    **provenance,
                    **variant.provenance,
                    "efficiency_measured_on": args.split,
                },
                efficiency_trace=trace,
            )
            print(f"[{name}]", _fmt(variant.metrics))


def cmd_compression_sweep(args) -> None:
    """Inference-time compression knob: re-run the benchmark per router setting.

    The checkpoint is loaded once per seed. For every ``--thresholds`` / ``--ratios``
    value the router decision is overridden (weights untouched) and the existing
    benchmark task (probe by default), the split-wide tokenizer statistics and the
    efficiency trace are recorded as condition ``knob_t<value>`` / ``knob_r<value>``.
    Train and evaluation features are both built under the knob setting. ``--test-protocol``
    adds the deduplicated split as a second record per setting from the same scoring
    pass; its compression and efficiency figures are those measured on the official split.
    """
    from helix.eval.benchmark import run_benchmark_task
    from helix.eval.compression import compression_knob, knob_settings, tokenizer_statistics
    from helix.eval.efficiency import measure_efficiency
    from helix.utils.seeding import seed_everything

    settings = knob_settings(args.thresholds, args.ratios)
    if not settings:
        raise ValueError("compression-sweep needs at least one --thresholds or --ratios value")
    config = load_config(args.config)
    task = args.task or Path(args.data).stem
    for seed in args.seeds:
        cfg, model, data, device, provenance = _load_trained(
            copy.deepcopy(config),
            Path(args.base_dir),
            args.run_name,
            args.data,
            args.tag,
            require_data_match=False,
            apply_masking=False,
        )
        if _skip_without_labels(task, data.records):
            return
        if cfg.model.tokenizer.mode != "dynamic":
            raise ValueError("The compression knob needs a dynamic-chunking checkpoint")
        for dataset in (data.train, data.val, data.test):
            dataset.base_seed = seed
        evaluation = data.val if args.split == "validation" else data.test
        if not len(evaluation):
            raise ValueError(f"Prepared dataset has no {args.split} split")
        for setting in settings:
            seed_everything(seed, deterministic=cfg.deterministic)
            # Fine-tuning modes change the weights (LoRA is injected in place), so each
            # setting starts from an untouched copy; the probes leave the model as is.
            work = model if args.mode in {"probe", "probe_torch"} else copy.deepcopy(model)
            override = (
                {"threshold": setting["value"]}
                if setting["kind"] == "threshold"
                else {"ratio": setting["value"]}
            )
            with compression_knob(work, **override):
                compression = tokenizer_statistics(
                    work, evaluation, cfg.data, device, batch_size=cfg.eval.batch_size
                )
                metrics, predictions = _with_predictions(run_benchmark_task(
                    work,
                    data.train,
                    evaluation,
                    max(2, data.train.num_functions),
                    cfg.data,
                    cfg.eval,
                    device,
                    mode=args.mode,
                    peft_config=cfg.peft,
                    steps=args.steps,
                    seed=seed,
                    return_predictions=True,
                ))
                efficiency, trace = measure_efficiency(
                    work,
                    evaluation,
                    cfg.data,
                    device,
                    batch_size=cfg.eval.batch_size,
                    return_trace=True,
                )
            knob = {
                "kind": setting["kind"],
                "value": setting["value"],
                "trained_threshold": cfg.model.tokenizer.boundary_threshold,
                "trained_target_compression": cfg.model.tokenizer.target_compression,
                "max_compression": cfg.model.tokenizer.max_compression,
            }
            # The leakage warning is the same for every setting: print it once.
            first = seed == args.seeds[0] and setting is settings[0]
            for variant in apply_test_protocol(
                args.test_protocol,
                args.split,
                data.train.records,
                evaluation.records,
                metrics,
                predictions,
                metric_names=cfg.eval.metrics,
                reverse_complement=args.dedup_reverse_complement,
                task=task,
                log=print if first else (lambda _message: None),
            ):
                variant.metrics["knob"] = knob
                variant.metrics["compression"] = compression
                variant.metrics["efficiency"] = efficiency
                name = _result_name(
                    task,
                    f"compression_sweep_{args.mode}_{setting['condition']}_{variant.split}"
                    f"_seed{seed}",
                )
                _write_evaluation(
                    cfg,
                    Path(args.base_dir),
                    args.run_name,
                    name,
                    workflow="compression_sweep",
                    task=task,
                    split=variant.split,
                    seed=seed,
                    condition=setting["condition"],
                    metrics=variant.metrics,
                    predictions=variant.predictions,
                    provenance={
                        **provenance,
                        **variant.provenance,
                        "efficiency_measured_on": args.split,
                        "compression_measured_on": args.split,
                    },
                    efficiency_trace=trace,
                )
                print(
                    f"[{name}] tokens={compression['backbone_tokens_mean']:.1f} "
                    f"ratio={compression['compression_ratio']:.2f} "
                    f"ms/batch={compression['wall_ms_per_batch']:.1f} "
                    f"guard={compression['guard_fired_fraction']:.2f} "
                    f"rar={compression['rar_adjusted_fraction']:.2f}",
                    _fmt({k: v for k, v in variant.metrics.items() if isinstance(v, float)}),
                )


def cmd_boundary_align(args) -> None:
    """Enrichment of learned boundaries at annotated features, with two nulls."""
    import numpy as np

    from helix.data.schema import read_jsonl
    from helix.eval import boundary_align as ba

    base_dir = Path(args.base_dir)
    cfg = _load_run_config(base_dir, args.run_name, load_config(args.config))
    cfg.run.run_name = args.run_name
    model, payload, device, checkpoint_path = _load_checkpoint(
        cfg, base_dir, args.run_name, args.tag
    )
    budget = cfg.data.max_length - 2  # bases that fit beside [CLS]/[SEP]
    length = min(args.length or budget, budget)
    shortest = max(cfg.data.min_length, 2 * args.window + 2)
    if length < shortest:
        raise ValueError(f"Window length {length} is below the minimum of {shortest}")
    inputs: dict[str, Path] = {}
    if args.data:
        if args.fasta or args.annotation:
            raise ValueError("Use either --data (RNA structure) or --fasta/--annotation")
        mode = "rna_structure"
        records = read_jsonl(args.data)
        if args.split != "all":
            records = [r for r in records if r.meta.get("source_split") == args.split]
        windows = [w for w in ba.structure_windows(records, length) if w.length >= shortest]
        if args.n_windows and len(windows) > args.n_windows:
            keep = np.sort(
                np.random.default_rng(args.seed).choice(len(windows), args.n_windows, replace=False)
            )
            windows = [windows[int(i)] for i in keep]
        available = list(ba.STRUCTURE_FEATURES)
        inputs["data"] = Path(args.data)
        split = args.split
    else:
        if not (args.fasta and args.annotation):
            raise ValueError("boundary-align needs --fasta and --annotation, or --data")
        mode = "genome"
        chroms = set(args.chroms) if args.chroms else None
        transcripts = ba.read_gtf_transcripts(args.annotation, chroms, args.transcript_biotype)
        chrom_seqs = ba.read_fasta(
            args.fasta,
            names=chroms if chroms is not None else set(transcripts),
            max_records=None if chroms is not None else args.max_chroms,
        )
        windows = ba.sample_genomic_windows(
            chrom_seqs,
            transcripts,
            n_windows=args.n_windows,
            length=length,
            seed=args.seed,
            sampling=args.sampling,
        )
        edges = {c: ba.transcript_feature_edges(transcripts[c]) for c in chrom_seqs}
        ba.attach_genomic_features(windows, edges, margin=args.window)
        available = list(ba.GENOME_FEATURES)
        inputs["fasta"] = Path(args.fasta)
        inputs["annotation"] = Path(args.annotation)
        split = "annotated_genome"
    if args.jaspar:
        motifs = ba.prepare_scan_motifs(
            args.jaspar, pvalue=args.fimo_thresh, max_motifs=args.max_motifs
        )
        for window in windows:
            window.features[ba.MOTIF_FEATURE] = ba.scan_motif_edges(
                window.sequence, motifs, both_strands=mode == "genome"
            )
        available.append(ba.MOTIF_FEATURE)
        inputs["motifs"] = Path(args.jaspar)
    features = list(args.features or available)
    unknown = sorted(set(features) - set(available))
    if unknown:
        raise ValueError(f"Features {unknown} are not available in {mode} mode: {available}")
    if not windows:
        raise ValueError("No windows to score")

    metrics, rows = ba.boundary_alignment(
        windows,
        lambda ws: ba.model_boundary_edges(
            model, ws, cfg.data, device, batch_size=cfg.eval.batch_size
        ),
        features,
        window=args.window,
        n_shuffle=args.n_shuffle,
        seed=args.seed,
        gc_half_window=args.gc_half_window,
        gc_bins=args.gc_bins,
        composition_pool=args.composition_pool,
    )
    metrics.update(
        {
            "mode": mode,
            "window_length": length,
            "sampling": args.sampling if mode == "genome" else "records",
            "motif_scan": (
                {"pvalue": args.fimo_thresh, "max_motifs": args.max_motifs}
                if args.jaspar
                else None
            ),
        }
    )
    hashes = {key: sha256_file(path) for key, path in inputs.items()}
    provenance = {
        "run_id": args.run_name,
        "checkpoint_tag": args.tag,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "data_hashes": hashes,
        "checkpoint_data_hashes": payload.get("manifest_hashes", {}),
        "evaluation_data_hashes": hashes,
        "checkpoint_data_match_required": False,
        "inputs": {key: str(path) for key, path in inputs.items()},
    }
    if args.task:
        task = args.task
    elif args.data:
        task = Path(args.data).stem
    else:
        task = f"genome_{Path(args.fasta).name.split('.')[0]}"
    name = _result_name(task, f"boundary_alignment_{args.condition}_seed{args.seed}")
    _write_evaluation(
        cfg,
        base_dir,
        args.run_name,
        name,
        workflow="boundary_alignment",
        task=task,
        split=split,
        seed=args.seed,
        condition=args.condition,
        metrics=metrics,
        predictions=rows,
        provenance=provenance,
        efficiency_trace=[],
    )
    print(f"[{name}] windows={metrics['n_windows']} boundaries={metrics['n_boundaries']}")
    for feature, stats in metrics["features"].items():
        shift, comp = stats["null_shift"], stats["null_composition"]
        print(
            f"  {feature:16s} obs={stats['observed_fraction']:.4f} "
            f"shift: mean={shift['mean']:.4f} p={shift['p_empirical']:.3g} "
            f"fold={shift['fold_enrichment'] or float('nan'):.2f} | "
            f"composition: mean={comp['mean']:.4f} p={comp['p_empirical']:.3g} "
            f"fold={comp['fold_enrichment'] or float('nan'):.2f}"
        )


def cmd_loso(args) -> None:
    from helix.eval.loso import loso_sweep
    from helix.utils.seeding import seed_everything

    config = load_config(args.config)
    for seed in args.seeds:
        cfg, model, data, device, provenance = _load_trained(
            copy.deepcopy(config),
            Path(args.base_dir),
            args.run_name,
            args.data,
            args.tag,
            require_data_match=False,
            apply_masking=False,
        )
        task = args.task or Path(args.data).stem
        if _skip_without_labels(task, data.records):
            return
        seed_everything(seed, deterministic=cfg.deterministic)
        # Each fold's probe is fitted once. The deduplicated scores come from that fit:
        # a fold's evaluation rows are dropped when they occur in its training set.
        result = loso_sweep(
            model,
            data.records,
            cfg.data,
            device,
            batch_size=cfg.eval.batch_size,
            seed=seed,
            include_predictions=True,
            dedup=True,
            dedup_reverse_complement=args.dedup_reverse_complement,
        )
        predictions = result.pop("predictions", [])
        dedup_result = result.pop("dedup", None)
        efficiency_dataset = data.test if len(data.test) else data.train
        efficiency, trace = _efficiency(cfg, model, efficiency_dataset, device)
        official = "leave_one_species_out"
        n_before = dedup_result["n_eval_before"] if dedup_result else 0
        n_after = dedup_result["n_eval_after"] if dedup_result else 0
        n_shared = dedup_result["leakage_exact_duplicates"] if dedup_result else 0
        counts = {
            "eval_split": official,
            "n_eval_before": n_before,
            "leakage_exact_duplicates": n_shared,
            "official_split_leaky": n_shared > 0,
            "dedup_reverse_complement": args.dedup_reverse_complement,
        }
        if n_shared:
            print(
                f"[{task}] LEAKY official {official}: {n_shared} exact sequence(s) "
                f"({n_before - n_after} of {n_before} fold evaluation rows) also occur "
                "in a fold's training set"
            )
        records: list[tuple[str, dict, list[dict], dict]] = []
        if args.test_protocol in ("official", "both"):
            records.append((
                official,
                {**result, "efficiency": efficiency},
                predictions,
                {**counts, "test_protocol": "official", "n_eval_after": n_before,
                 "n_dropped_train_duplicates": 0},
            ))
        if args.test_protocol in ("dedup", "both"):
            usable = bool(dedup_result) and "mean_mcc_gap" in dedup_result
            if not usable:
                message = f"[{task}] no LOSO fold keeps both partitions after dedup"
                if args.test_protocol == "dedup":
                    raise ValueError(message)
                print(f"{message}; no {dedup_split_name(official)} record written")
            else:
                records.append((
                    dedup_split_name(official),
                    {**dedup_result, "efficiency": efficiency},
                    [row for row in predictions if not row.get("exact_train_duplicate")],
                    {**counts, "test_protocol": "dedup", "n_eval_after": n_after,
                     "n_dropped_train_duplicates": n_before - n_after},
                ))
        for split, metrics, rows, protocol_fields in records:
            suffix = "_dedup" if split != official else ""
            name = _result_name(task, f"loso_{args.condition}{suffix}_seed{seed}")
            _write_evaluation(
                cfg,
                Path(args.base_dir),
                args.run_name,
                name,
                workflow="loso",
                task=task,
                split=split,
                seed=seed,
                condition=args.condition,
                metrics=metrics,
                predictions=rows,
                provenance={**provenance, **protocol_fields},
                efficiency_trace=trace,
            )
            print(f"[{name}]", json.dumps(_round_metrics(metrics), indent=2))


def cmd_motif_validate(args) -> None:
    from helix.eval.motif import validate_motifs
    from helix.utils.seeding import seed_everything

    base_config = load_config(args.config)
    for seed in args.seeds:
        cfg, model, data, device, provenance = _load_trained(
            copy.deepcopy(base_config),
            Path(args.base_dir),
            args.run_name,
            args.data,
            args.tag,
            require_data_match=False,
            apply_masking=False,
        )
        seed_everything(seed, deterministic=cfg.deterministic)
        evaluation = data.val if args.split == "validation" else data.test
        if not len(evaluation):
            raise ValueError(f"Prepared dataset has no {args.split} split")
        metrics, predictions = validate_motifs(
            model,
            evaluation,
            cfg.data,
            device,
            batch_size=cfg.eval.batch_size,
            seed=seed,
            randomize_filters=args.condition == "random_filter_control",
            readout=args.readout,
            train_dataset=data.train,
        )
        efficiency, trace = _efficiency(cfg, model, evaluation, device)
        metrics["efficiency"] = efficiency
        task = args.task or Path(args.data).stem
        name = _result_name(
            task, f"motif_validation_{args.readout}_{args.condition}_{args.split}_seed{seed}"
        )
        # The readout is part of the workflow so probe and head results never pool.
        workflow = "motif_validation" if args.readout == "probe" else "motif_validation_head"
        _write_evaluation(
            cfg,
            Path(args.base_dir),
            args.run_name,
            name,
            workflow=workflow,
            task=task,
            split=args.split,
            seed=seed,
            condition=args.condition,
            metrics=metrics,
            predictions=predictions,
            provenance=provenance,
            efficiency_trace=trace,
        )
        print(f"[{name}]", _fmt(metrics))


def cmd_classical_baseline(args) -> None:
    """Run train-only character k-mer baselines without loading a checkpoint.

    ``--test-protocol`` picks the scored split: ``official`` (leaky splits are recorded,
    not refused), ``dedup`` (rows whose sequence occurs in train are removed; split
    name ``<split>_dedup``) or ``both`` (one fit, two records per model and seed).
    """
    from helix.build import build_run_data
    from helix.eval.classical import assert_classical_split_safe, run_classical_baseline
    from helix.utils.seeding import seed_everything

    config = load_config(args.config)
    data = build_run_data(config, args.data, emit_positive=False, apply_masking=False,
                          filter_modalities=False)  # task data, never modality-filtered
    task = args.task or Path(args.data).stem
    if _skip_without_labels(task, data.records):
        return
    evaluation = data.val if args.split == "validation" else data.test
    if not len(data.train) or not len(evaluation):
        raise ValueError(
            f"Classical baseline requires non-empty train and {args.split} splits"
        )
    protocol = args.test_protocol
    # An official split that repeats train sequences is scored and flagged, not refused.
    allow_duplicates = args.allow_train_test_duplicates or protocol in ("official", "both")
    report = dedup_report(
        data.train.records,
        evaluation.records,
        reverse_complement=args.dedup_reverse_complement,
    )
    warning = leak_warning(report, args.split, task)
    if warning:
        print(warning)
    scored = evaluation
    dedup_mask = None
    dedup_leakage: dict[str, Any] = {}
    if protocol in ("dedup", "both") and report.n_eval_after == 0:
        message = (
            f"[{task}] {args.split} split is empty after removing train duplicates "
            f"({report.n_eval_before} rows)"
        )
        if protocol == "dedup":
            raise ValueError(message)
        print(f"{message}; no {dedup_split_name(args.split)} record written")
    elif protocol == "dedup":
        scored, _ = dedup_dataset(
            data.train, evaluation, reverse_complement=args.dedup_reverse_complement
        )
    elif protocol == "both":
        dedup_mask = report.keep
        # The kept rows must carry no train sequence: check it rather than assume it.
        dedup_leakage = assert_classical_split_safe(
            data.train.records,
            [r for r, keep in zip(evaluation.records, report.keep, strict=True) if keep],
            group_key=data.train.config.split_group_key,
        )
    provenance = {
        "run_id": args.run_name,
        "checkpoint_tag": None,
        "checkpoint_sha256": None,
        "data_hashes": _data_hashes(args.data, data.records),
        "split": args.split,
    }
    for seed in args.seeds:
        seed_everything(seed, deterministic=config.deterministic)
        for model_name in args.models:
            result = run_classical_baseline(
                data.train,
                scored,
                model_name=model_name,
                seed=seed,
                metrics=config.eval.metrics,
                k_min=args.k_min,
                k_max=args.k_max,
                min_df=args.min_df,
                max_features=args.max_features,
                c=args.c,
                allow_exact_duplicates=allow_duplicates,
                eval_subsets={"dedup": dedup_mask} if dedup_mask is not None else None,
            )
            # (protocol, split name, metrics, predictions, fit metadata) per record.
            outputs: list[tuple[str, str, dict, list, dict]] = []
            if protocol in ("official", "both"):
                outputs.append(
                    ("official", args.split, result.metrics, result.predictions, result.metadata)
                )
            if protocol == "dedup":
                outputs.append((
                    "dedup", dedup_split_name(args.split), result.metrics,
                    result.predictions, result.metadata,
                ))
            elif "dedup" in result.subsets:
                sub_metrics, sub_predictions = result.subsets["dedup"]
                outputs.append((
                    "dedup", dedup_split_name(args.split), sub_metrics, sub_predictions,
                    {**result.metadata, "n_evaluation": report.n_eval_after,
                     "leakage_checks": dedup_leakage},
                ))
            for kind, split, metrics, predictions, metadata in outputs:
                condition = f"tfidf_char_{model_name}"
                name = _result_name(task, f"classical_{model_name}_{split}_seed{seed}")
                write_canonical_result(
                    _run_dir(config, Path(args.base_dir), args.run_name),
                    name,
                    run_id=args.run_name,
                    workflow="classical_baseline",
                    task=task,
                    split=split,
                    seed=seed,
                    condition=condition,
                    metrics=metrics,
                    predictions=predictions,
                    efficiency_trace=[],
                    provenance={
                        **provenance,
                        "split": split,
                        **protocol_provenance(kind, report, eval_split=args.split),
                        "matched_compute": {
                            "feature_extractor": "character_kmer_tfidf",
                            "k_min": args.k_min,
                            "k_max": args.k_max,
                            "min_df": args.min_df,
                            "max_features": args.max_features,
                            "c": args.c,
                            "seed": seed,
                        },
                        "leakage_checks": metadata["leakage_checks"],
                        "vocabulary_sha256": metadata["vocabulary_sha256"],
                    },
                    config={**config.to_dict(), "classical_baseline": metadata},
                )
                print(f"[{name}]", _fmt(metrics))


def cmd_ablation_configs(args) -> None:
    from helix.config.loader import save_config
    from helix.eval.ablations import EXPERIMENT_MATRIX, list_ablations, make_ablation_config

    base = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = args.conditions or list_ablations()
    unknown = set(names) - set(list_ablations())
    if unknown:
        raise ValueError(
            f"Unknown config-backed ablation conditions: {sorted(unknown)}"
        )
    configs = []
    for name in names:
        for seed in args.seeds:
            config = make_ablation_config(base, name)
            config.seed = seed
            config.run.run_name = f"{base.profile}-ablation-{name}-seed{seed}"
            path = out / name / f"seed{seed}.yaml"
            save_config(config, path)
            configs.append(
                {
                    "condition": name,
                    "seed": seed,
                    "run_id": config.run.run_name,
                    "config": str(path),
                    "max_steps": config.train.max_steps,
                }
            )
    manifest = {
        "schema": "helix.ablation-sweep.v1",
        "required_seeds": args.seeds,
        "matched_compute": {
            "max_steps": base.train.max_steps,
            "batch_size": base.train.batch_size,
            "grad_accum_steps": base.train.grad_accum_steps,
        },
        "experiment_matrix": EXPERIMENT_MATRIX,
        "configs": configs,
        "evaluation_only_controls": ["random_filter_control"],
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    (out / "sweep_manifest.json").write_text(payload, encoding="utf-8")
    results_manifest = Path(args.base_dir) / "results" / "ablations" / "sweep_manifest.json"
    results_manifest.parent.mkdir(parents=True, exist_ok=True)
    results_manifest.write_text(payload, encoding="utf-8")
    print(f"Wrote {len(configs)} seeded ablation configs to {out}")


def cmd_result_tables(args) -> None:
    from helix.eval.ablations import conditions_for_groups
    from helix.eval.results import (
        load_canonical_results,
        summarize_results,
        write_summary_tables,
    )

    paths: list[Path] = []
    for value in args.input:
        path = Path(value)
        if path.is_dir():
            paths.extend(sorted(path.rglob("canonical/*.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Canonical result input not found: {path}")
    required = list(args.require_condition)
    if args.matrix_group:
        required.extend(conditions_for_groups(args.matrix_group))
    results = load_canonical_results(paths)
    if required:
        observed = {result["condition"] for result in results}
        missing = set(required) - observed
        if missing:
            raise ValueError(f"Required result conditions are missing: {sorted(missing)}")
    rows = summarize_results(
        results,
        required_seeds=args.seeds,
        required_metrics=args.metric,
        baseline=args.baseline,
    )
    write_summary_tables(rows, args.out)
    print(f"Wrote {len(rows)} canonical result rows to {args.out}")


# ------------------------------------------------------------------ parser ------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="helix", description="HELIX joint DNA/RNA foundation model")
    p.add_argument("--base-dir", default="helix_model", help="root for results/ and checkpoints/")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("env", help="print environment report").set_defaults(func=cmd_env)

    sp = sub.add_parser("prepare", help="prepare synthetic or public sequence data")
    sp.add_argument("--config", default="tiny")
    sp.add_argument("--out", default="helix_model/data")
    sp.add_argument(
        "--source",
        required=True,
        choices=["synthetic", "gue", "genomic_benchmarks", "rfam", "beacon", "nt"],
    )
    sp.add_argument(
        "--task",
        default="prom_core_all",
        help="GUE/Genomic Benchmarks config, Rfam accession(s), BEACON task, or NT task ("
        + ", ".join(NT_TASKS)
        + ")",
    )
    sp.add_argument("--input", default=None, help="local split directory or source file")
    sp.add_argument(
        "--source-split",
        default=None,
        choices=["train", "validation", "dev", "test"],
        help="official split for a single local CSV whose name does not encode it",
    )
    sp.add_argument(
        "--rfam-max-per-family",
        type=int,
        default=2000,
        help="seeded, cluster-aware cap on records per Rfam family (0 = uncapped)",
    )
    sp.set_defaults(func=cmd_prepare)

    st = sub.add_parser("train", help="pre-train HELIX")
    st.add_argument("--config", default="tiny")
    st.add_argument("--data", default=None)
    st.add_argument("--synthetic", action="store_true", help="use generated smoke-test data")
    st.add_argument("--run-name", default=None)
    st.add_argument("--steps", type=int, default=None, help="override max_steps (single stage)")
    st.add_argument("--until-step", type=int, default=None, help="stop early without changing horizon")
    st.add_argument("--resume", action="store_true")
    st.set_defaults(func=cmd_train)

    for verb, fn, helptext in [
        ("validate", cmd_validate, "validation-split evaluation (model selection)"),
        ("final-test", cmd_final_test, "one-shot test-split evaluation"),
    ]:
        s = sub.add_parser(verb, help=helptext)
        s.add_argument("--config", default="tiny")
        s.add_argument("--run-name", required=True)
        s.add_argument("--data", default=None)
        s.add_argument("--synthetic", action="store_true")
        s.add_argument("--tag", default="best")
        s.set_defaults(func=fn)

    sm = sub.add_parser("motif-export", help="export PWMs/seqlets/MEME from a checkpoint")
    sm.add_argument("--config", default="tiny")
    sm.add_argument("--run-name", required=True)
    sm.add_argument("--data", default=None)
    sm.add_argument("--synthetic", action="store_true")
    sm.add_argument("--tag", default="best")
    sm.add_argument("--out", default=None)
    sm.add_argument("--max-examples", type=int, default=128)
    sm.set_defaults(func=cmd_motif_export)

    sc = sub.add_parser("continual", help="run a sequential continual-learning stream")
    sc.add_argument("--config", default="tiny")
    sc.add_argument("--run-name", default=None)
    sc.add_argument("--data", default=None)
    sc.add_argument("--tag", default="best")
    sc.add_argument("--synthetic", action="store_true")
    sc.add_argument("--tasks", type=int, default=3)
    sc.add_argument("--steps", type=int, default=60)
    sc.add_argument(
        "--mode",
        choices=["isolated", "shared", "shared_plain", "routed"],
        default="isolated",
        help="shared_plain is shared mode without EWC and replay (the H4 control)",
    )
    sc.add_argument("--task-field", choices=["species", "condition"], default="condition")
    sc.set_defaults(func=cmd_continual)

    se = sub.add_parser("eval", help="probe / lora / efficiency evaluation")
    se.add_argument("--config", default="tiny")
    se.add_argument("--run-name", required=True)
    se.add_argument("--data", default=None)
    se.add_argument("--synthetic", action="store_true")
    se.add_argument("--tag", default="best")
    se.add_argument("--mode", default="probe", choices=["probe", "lora", "efficiency"])
    se.add_argument("--steps", type=int, default=100)
    se.set_defaults(func=cmd_eval)

    sb = sub.add_parser("benchmark", help="evaluate a checkpoint on an official split")
    sb.add_argument("--config", default="tiny")
    sb.add_argument("--run-name", required=True)
    sb.add_argument("--data", required=True)
    sb.add_argument("--tag", default="best")
    sb.add_argument("--mode", default="probe", choices=["probe", "probe_torch", "lora", "full"])
    sb.add_argument("--split", default="test", choices=["validation", "test"])
    sb.add_argument("--steps", type=int, default=300)
    sb.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sb.add_argument("--condition", default="full")
    sb.add_argument("--task", default=None)
    _add_protocol_args(sb)
    sb.set_defaults(func=cmd_benchmark)

    sk = sub.add_parser(
        "compression-sweep",
        help="inference-time compression knob: benchmark per router threshold / target ratio",
    )
    sk.add_argument("--config", default="tiny")
    sk.add_argument("--run-name", required=True)
    sk.add_argument("--data", required=True)
    sk.add_argument("--tag", default="best")
    sk.add_argument("--task", default=None)
    sk.add_argument(
        "--thresholds", type=float, nargs="*", default=[0.3, 0.4, 0.5, 0.6, 0.7],
        help="boundary thresholds tau (condition knob_t<tau>)",
    )
    sk.add_argument(
        "--ratios", type=float, nargs="*", default=[],
        help="target compression ratios r, per-sequence threshold (condition knob_r<r>)",
    )
    sk.add_argument("--mode", default="probe", choices=["probe", "probe_torch", "lora", "full"])
    sk.add_argument("--split", default="test", choices=["validation", "test"])
    sk.add_argument("--steps", type=int, default=300)
    sk.add_argument("--seeds", type=int, nargs="+", default=[0])
    _add_protocol_args(sk)
    sk.set_defaults(func=cmd_compression_sweep)

    sba = sub.add_parser(
        "boundary-align",
        help="enrichment of learned boundaries at annotated features (shift and composition nulls)",
    )
    sba.add_argument("--config", default="tiny")
    sba.add_argument("--run-name", required=True)
    sba.add_argument("--tag", default="best")
    sba.add_argument("--fasta", default=None, help="genome FASTA (.gz allowed); genome mode")
    sba.add_argument("--annotation", default=None, help="GTF (.gz allowed) for --fasta")
    sba.add_argument(
        "--data", default=None,
        help="prepared JSONL with RNA pairing labels (structure / meta.dot_bracket); RNA mode",
    )
    sba.add_argument(
        "--features", nargs="+", default=None,
        choices=[
            "splice_donor", "splice_acceptor", "exon_start", "exon_end", "tss",
            "stem_loop", "stem_start", "stem_end", "tfbs_edge",
        ],
        help="default: every feature of the mode (plus tfbs_edge with --jaspar)",
    )
    sba.add_argument("--jaspar", default=None, help="MEME motifs to scan for tfbs_edge")
    sba.add_argument("--fimo-thresh", type=float, default=1e-4, help="motif-hit p value")
    sba.add_argument("--max-motifs", type=int, default=100, help="top-IC motifs scanned")
    sba.add_argument("--window", type=int, default=10, help="+/- bp around a feature edge")
    sba.add_argument("--n-shuffle", type=int, default=100)
    sba.add_argument("--seed", type=int, default=0)
    sba.add_argument("--n-windows", type=int, default=200)
    sba.add_argument("--length", type=int, default=None, help="window bp (default max_length - 2)")
    sba.add_argument("--chroms", nargs="+", default=None)
    sba.add_argument("--max-chroms", type=int, default=1, help="FASTA records read without --chroms")
    sba.add_argument("--sampling", choices=["genic", "uniform"], default="genic")
    sba.add_argument("--transcript-biotype", default=None, help="e.g. protein_coding")
    sba.add_argument(
        "--split", default="test",
        help="RNA mode: source split to score (train, validation, test or all)",
    )
    sba.add_argument("--gc-half-window", type=int, default=25)
    sba.add_argument("--gc-bins", type=int, default=10)
    sba.add_argument(
        "--composition-pool", choices=["global", "window"], default="global",
        help="composition null draws from all windows (default) or the boundary's own window",
    )
    sba.add_argument("--condition", default="full")
    sba.add_argument("--task", default=None)
    sba.set_defaults(func=cmd_boundary_align)

    sl = sub.add_parser("loso", help="leave-one-species-out evaluation")
    sl.add_argument("--config", default="tiny")
    sl.add_argument("--run-name", required=True)
    sl.add_argument("--data", required=True)
    sl.add_argument("--tag", default="best")
    sl.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sl.add_argument("--condition", default="full")
    sl.add_argument("--task", default=None)
    _add_protocol_args(sl)
    sl.set_defaults(func=cmd_loso)

    smv = sub.add_parser(
        "motif-validate", help="validate motif labels with a random-filter control"
    )
    smv.add_argument("--config", default="tiny")
    smv.add_argument("--run-name", required=True)
    smv.add_argument("--data", required=True)
    smv.add_argument("--tag", default="best")
    smv.add_argument("--split", default="test", choices=["validation", "test"])
    smv.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    smv.add_argument("--condition", default="full")
    smv.add_argument("--task", default=None)
    smv.add_argument(
        "--readout",
        choices=["probe", "head"],
        default="probe",
        help="probe: logistic probes on PWM-filter activations fitted on the train split "
        "(works for every condition); head: the motif-presence head itself",
    )
    smv.set_defaults(func=cmd_motif_validate)

    scb = sub.add_parser(
        "classical-baseline",
        help="train-only character k-mer TF-IDF logistic/SVM baselines",
    )
    scb.add_argument("--config", default="research_16gb")
    scb.add_argument("--run-name", required=True)
    scb.add_argument("--data", required=True)
    scb.add_argument("--split", default="test", choices=["validation", "test"])
    scb.add_argument("--models", nargs="+", choices=["logistic", "svm"], default=["logistic", "svm"])
    scb.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    scb.add_argument("--k-min", type=int, default=3)
    scb.add_argument("--k-max", type=int, default=6)
    scb.add_argument("--min-df", type=int, default=1)
    scb.add_argument("--max-features", type=int, default=250_000)
    scb.add_argument("--c", type=float, default=1.0)
    scb.add_argument("--task", default=None)
    _add_protocol_args(scb)
    scb.add_argument(
        "--allow-train-test-duplicates", action="store_true",
        help="record exact train/evaluation sequence overlap (leakage_exact_duplicates) "
        "instead of refusing; implied by --test-protocol official and both",
    )
    scb.set_defaults(func=cmd_classical_baseline)

    sa = sub.add_parser("ablation-configs", help="materialize reproducible ablation YAMLs")
    sa.add_argument("--config", default="research_16gb")
    sa.add_argument("--out", default="helix_model/configs/ablations")
    sa.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sa.add_argument("--conditions", nargs="+", default=None)
    sa.set_defaults(func=cmd_ablation_configs)

    sr = sub.add_parser(
        "result-tables", help="build statistics and tables from canonical result JSON"
    )
    sr.add_argument("--input", action="append", required=True)
    sr.add_argument("--out", type=Path, default=Path("helix_model/results/paper"))
    sr.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    sr.add_argument("--metric", action="append", default=None)
    sr.add_argument("--baseline", default="full")
    sr.add_argument("--require-condition", action="append", default=[])
    sr.add_argument(
        "--matrix-group",
        action="append",
        default=[],
        help="fail unless every condition in this experiment-matrix group is present",
    )
    sr.set_defaults(func=cmd_result_tables)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
