"""Task-appropriate evaluation metrics.

Wraps scikit-learn to report MCC, macro-F1, AUROC/AUPRC, accuracy for classification;
Spearman/Pearson for regression; masked accuracy/perplexity for MLM; and F1 / top-L
precision for RNA base-pairing. All functions are defensive about degenerate inputs
(single class, empty arrays) so evaluation never crashes mid-run.
"""

from __future__ import annotations

import math

import numpy as np


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    want = set(metrics) if metrics else {"accuracy", "mcc", "macro_f1", "auroc", "auprc"}
    out: dict[str, float] = {}
    if y_true.size == 0:
        return dict.fromkeys(want, 0.0)

    if "accuracy" in want:
        out["accuracy"] = float(accuracy_score(y_true, y_pred))
    if "mcc" in want:
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred)) if np.unique(y_true).size > 1 else 0.0
    if "macro_f1" in want:
        out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if y_prob is not None and np.unique(y_true).size > 1:
        try:
            if y_prob.ndim == 1 or y_prob.shape[1] == 2:
                p = y_prob if y_prob.ndim == 1 else y_prob[:, 1]
                if "auroc" in want:
                    out["auroc"] = float(roc_auc_score(y_true, p))
                if "auprc" in want:
                    out["auprc"] = float(average_precision_score(y_true, p))
            else:
                if "auroc" in want:
                    out["auroc"] = float(
                        roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                    )
        except ValueError:
            pass
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from scipy.stats import pearsonr, spearmanr

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mse = float(np.mean((y_true - y_pred) ** 2)) if y_true.size else 0.0
    var = float(np.var(y_true)) if y_true.size else 0.0
    r2 = float(1.0 - mse / var) if var > 1e-12 else 0.0
    out = {
        "mse": mse,
        "rmse": float(math.sqrt(max(mse, 0.0))),
        "mae": float(np.mean(np.abs(y_true - y_pred))) if y_true.size else 0.0,
        "r2": r2,
    }
    if y_true.size > 1 and np.std(y_pred) > 0 and np.std(y_true) > 0:
        out["spearman"] = float(spearmanr(y_true, y_pred).correlation)
        out["pearson"] = float(pearsonr(y_true, y_pred)[0])
    else:
        out["spearman"] = 0.0
        out["pearson"] = 0.0
    return out


def mlm_metrics(loss: float, accuracy: float) -> dict[str, float]:
    return {"mlm_loss": loss, "mlm_accuracy": accuracy, "perplexity": math.exp(min(loss, 20))}


def rna_pairing_metrics(
    pred_pairs: set[tuple[int, int]], true_pairs: set[tuple[int, int]], length: int
) -> dict[str, float]:
    """F1 / precision / recall and top-L precision for base-pairing predictions."""
    if not true_pairs:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "top_l_precision": 0.0}
    tp = len(pred_pairs & true_pairs)
    precision = tp / max(1, len(pred_pairs))
    recall = tp / max(1, len(true_pairs))
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    top_l = list(pred_pairs)[:length]
    top_l_tp = len(set(top_l) & true_pairs)
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "top_l_precision": top_l_tp / max(1, len(top_l)),
    }


def domain_gap(in_domain_mcc: float, out_domain_mcc: float) -> dict[str, float]:
    """In- vs out-of-domain MCC gap for leave-one-species-out generalisation."""
    return {
        "in_domain_mcc": in_domain_mcc,
        "out_domain_mcc": out_domain_mcc,
        "mcc_gap": in_domain_mcc - out_domain_mcc,
    }
