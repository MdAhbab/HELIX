"""Evaluation: metrics, probing, fine-tuning, benchmarks, LOSO, efficiency, ablations."""

from __future__ import annotations

from helix.eval.ablations import (
    ABLATIONS,
    EXPERIMENT_MATRIX,
    list_ablations,
    make_ablation_config,
)
from helix.eval.benchmark import run_benchmark_task
from helix.eval.dedup import (
    TEST_PROTOCOLS,
    DedupReport,
    apply_test_protocol,
    dedup_dataset,
    dedup_records,
    dedup_report,
    dedup_split_name,
    dedup_splits,
    rescore_predictions,
)
from helix.eval.efficiency import compare_tokenization, measure_efficiency
from helix.eval.finetune import full_finetune, lora_finetune
from helix.eval.loso import leave_one_species_out, loso_sweep
from helix.eval.metrics import (
    classification_metrics,
    domain_gap,
    mlm_metrics,
    regression_metrics,
    rna_pairing_metrics,
)
from helix.eval.motif import validate_motifs
from helix.eval.probing import linear_probe_sklearn, linear_probe_torch
from helix.eval.results import (
    load_canonical_results,
    summarize_results,
    write_canonical_result,
    write_summary_tables,
)
from helix.eval.supervised import evaluate_classifier, extract_embeddings, train_classifier_head

__all__ = [
    "ABLATIONS",
    "EXPERIMENT_MATRIX",
    "TEST_PROTOCOLS",
    "DedupReport",
    "apply_test_protocol",
    "classification_metrics",
    "compare_tokenization",
    "dedup_dataset",
    "dedup_records",
    "dedup_report",
    "dedup_split_name",
    "dedup_splits",
    "domain_gap",
    "evaluate_classifier",
    "extract_embeddings",
    "full_finetune",
    "leave_one_species_out",
    "linear_probe_sklearn",
    "linear_probe_torch",
    "list_ablations",
    "lora_finetune",
    "load_canonical_results",
    "loso_sweep",
    "make_ablation_config",
    "measure_efficiency",
    "mlm_metrics",
    "regression_metrics",
    "rescore_predictions",
    "rna_pairing_metrics",
    "run_benchmark_task",
    "summarize_results",
    "train_classifier_head",
    "validate_motifs",
    "write_canonical_result",
    "write_summary_tables",
]
