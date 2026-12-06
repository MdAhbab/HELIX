"""Unsupervised clustering, representation geometry, regression, and failure-mode diagnostics.

Provides model-agnostic and HELIX-specific analyses requested to evaluate both
advantages and honest limitations ("drawbacks"):

1. **Clustering & Representation Geometry** (:func:`evaluate_clustering`,
   :func:`representation_geometry`): K-Means & Agglomerative ARI/NMI/V-measure/purity,
   cosine & Euclidean Silhouette, Davies-Bouldin, Calinski-Harabasz, 1-NN/5-NN cosine
   retrieval, effective rank (eRank), anisotropy, and within/between-class cosine margin.
2. **Continuous Regression** (:func:`evaluate_regression_probe`,
   :func:`fit_regression_model`): frozen Ridge regression (alpha chosen on validation
   Spearman, scored once on test) and neural MSE/SmoothL1 fine-tuning reporting
   Pearson r, Spearman rho, R^2, RMSE, and MAE.
3. **Strand Symmetry & 1-bp Variant Sensitivity** (:func:`evaluate_rc_symmetry`,
   :func:`evaluate_snp_sensitivity`): quantifies DNA RC-invariance vs RNA 5'->3'
   polarity, router boundary mirror agreement, and single-nucleotide perturbation
   sensitivity / boundary-flip rate (stress-testing dynamic-chunking over-smoothing).
4. **Per-Base RNA Secondary Structure Probe** (:func:`evaluate_token_structure_probe`):
   scores frozen base-resolution hidden states on 3-state base pairing labels to test
   whether the hourglass + gated refiner preserves nucleotide-level structure.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.data.encoding import encode_sequence
from helix.data.masking import IGNORE_INDEX
from helix.eval.metrics import classification_metrics, regression_metrics
from helix.model.helix import HelixModel
from helix.model.rc import reverse_complement_view
from helix.utils.env import inference_autocast
from helix.vocab import CLS_ID, PAD_ID, SEP_ID, Modality, Strand


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    total = 0
    for c in np.unique(y_pred):
        _, counts = np.unique(y_true[y_pred == c], return_counts=True)
        total += int(counts.max())
    return float(total / y_true.size)


def representation_geometry(
    embeddings: np.ndarray,
    labels: np.ndarray | None = None,
    *,
    max_pairs: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Effective rank (eRank), anisotropy, and class cosine-separation geometry."""
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        return {"n_samples": float(x.shape[0] if x.ndim >= 1 else 0), "effective_rank": 0.0}
    n, dim = x.shape
    centered = x - x.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    sv_sum = float(sv.sum())
    if sv_sum > 1e-12:
        p = sv / sv_sum
        p = p[p > 1e-12]
        erank = float(math.exp(-float(np.sum(p * np.log(p)))))
    else:
        erank = 0.0

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, max_pairs), replace=False) if n > max_pairs else np.arange(n)
    unit = _l2_normalize(x[idx])
    sim = unit @ unit.T
    off = ~np.eye(sim.shape[0], dtype=bool)
    anisotropy = float(sim[off].mean()) if off.any() else 0.0

    out: dict[str, float] = {
        "n_samples": float(n),
        "dim": float(dim),
        "effective_rank": erank,
        "effective_rank_ratio": float(erank / max(1, min(n, dim))),
        "anisotropy_mean_cos": anisotropy,
        "mean_l2_norm": float(np.linalg.norm(x, axis=1).mean()),
    }
    if labels is not None:
        y = np.asarray(labels)[idx]
        same = (y[:, None] == y[None, :]) & off
        diff = (y[:, None] != y[None, :]) & off
        if same.any() and diff.any():
            w_cos = float(sim[same].mean())
            b_cos = float(sim[diff].mean())
            out["within_class_cos"] = w_cos
            out["between_class_cos"] = b_cos
            out["cosine_separation_margin"] = w_cos - b_cos
    return out


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    train_embeddings: np.ndarray | None = None,
    train_labels: np.ndarray | None = None,
    seed: int = 0,
    max_points: int = 4000,
    include_pca2d: bool = False,
) -> dict[str, Any]:
    """Unsupervised clustering (K-Means + Agglomerative), Silhouette, and k-NN retrieval."""
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import (
        adjusted_rand_score,
        calinski_harabasz_score,
        davies_bouldin_score,
        f1_score,
        normalized_mutual_info_score,
        silhouette_score,
        v_measure_score,
    )
    from sklearn.neighbors import KNeighborsClassifier

    x = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels)
    classes = np.unique(y)
    if x.shape[0] < 4 or classes.size < 2:
        return {"error": "clustering requires at least 4 samples and 2 classes"}

    rng = np.random.default_rng(seed)
    if x.shape[0] > max_points:
        keep = rng.choice(x.shape[0], size=max_points, replace=False)
        x_sub, y_sub = x[keep], y[keep]
    else:
        x_sub, y_sub = x, y

    unit = _l2_normalize(x_sub)
    k = int(np.unique(y_sub).size)
    metrics: dict[str, Any] = {
        "n_evaluated": int(x_sub.shape[0]),
        "n_classes": k,
        "geometry": representation_geometry(x_sub, y_sub, seed=seed),
    }

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    km_pred = km.fit_predict(unit)
    metrics["kmeans"] = {
        "ari": float(adjusted_rand_score(y_sub, km_pred)),
        "nmi": float(normalized_mutual_info_score(y_sub, km_pred)),
        "v_measure": float(v_measure_score(y_sub, km_pred)),
        "purity": _cluster_purity(y_sub, km_pred),
    }

    agg = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
    agg_pred = agg.fit_predict(unit)
    metrics["agglomerative_cosine"] = {
        "ari": float(adjusted_rand_score(y_sub, agg_pred)),
        "nmi": float(normalized_mutual_info_score(y_sub, agg_pred)),
        "v_measure": float(v_measure_score(y_sub, agg_pred)),
        "purity": _cluster_purity(y_sub, agg_pred),
    }

    metrics["silhouette_cosine"] = float(silhouette_score(unit, y_sub, metric="cosine"))
    metrics["silhouette_euclidean"] = float(silhouette_score(x_sub, y_sub, metric="euclidean"))
    metrics["davies_bouldin"] = float(davies_bouldin_score(unit, y_sub))
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(unit, y_sub))

    # Non-parametric 1-NN and 5-NN cosine retrieval (zero learned weights).
    if train_embeddings is not None and train_labels is not None and len(train_embeddings) >= 5:
        x_ref = _l2_normalize(np.asarray(train_embeddings, dtype=np.float32))
        y_ref = np.asarray(train_labels)
        x_q = _l2_normalize(x)
        y_q = y
        for nn_k in (1, 5):
            if len(x_ref) < nn_k:
                continue
            knn = KNeighborsClassifier(n_neighbors=nn_k, metric="cosine")
            knn.fit(x_ref, y_ref)
            pred = knn.predict(x_q)
            metrics[f"knn{nn_k}_accuracy"] = float((pred == y_q).mean())
            metrics[f"knn{nn_k}_macro_f1"] = float(
                f1_score(y_q, pred, average="macro", zero_division=0)
            )
    else:
        # Leave-one-out cosine 1-NN directly on the evaluation subset.
        sim = unit @ unit.T
        np.fill_diagonal(sim, -np.inf)
        nn1 = y_sub[sim.argmax(axis=1)]
        metrics["loo_1nn_accuracy"] = float((nn1 == y_sub).mean())
        metrics["loo_1nn_macro_f1"] = float(
            f1_score(y_sub, nn1, average="macro", zero_division=0)
        )

    if include_pca2d and x_sub.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=seed)
        coords = pca.fit_transform(unit)
        metrics["pca2d"] = {
            "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "x": [round(float(v), 4) for v in coords[:, 0]],
            "y": [round(float(v), 4) for v in coords[:, 1]],
            "label": [int(v) if isinstance(v, (int, np.integer)) else str(v) for v in y_sub],
        }
    return metrics


def evaluate_regression_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Frozen Ridge regression probe: select alpha on validation Spearman, score once on test."""
    from sklearn.linear_model import Ridge

    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    x_va = np.asarray(x_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=np.float64).ravel()
    x_te = np.asarray(x_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.float64).ravel()

    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    x_tr_s = (x_tr - mean) / std
    x_va_s = (x_va - mean) / std
    x_te_s = (x_te - mean) / std

    best_alpha = float(alphas[0])
    best_val_score = -math.inf
    best_val_metrics: dict[str, float] = {}
    best_model = None
    grid_log: list[dict[str, float]] = []

    for alpha in alphas:
        reg = Ridge(alpha=float(alpha))
        reg.fit(x_tr_s, y_tr)
        val_pred = reg.predict(x_va_s)
        vm = regression_metrics(y_va, val_pred)
        score = vm["spearman"] if math.isfinite(vm["spearman"]) else -vm["mse"]
        grid_log.append({"alpha": float(alpha), **vm})
        if score > best_val_score:
            best_val_score = score
            best_alpha = float(alpha)
            best_val_metrics = vm
            best_model = reg

    assert best_model is not None
    test_pred = best_model.predict(x_te_s)
    test_metrics = regression_metrics(y_te, test_pred)
    return {
        "selected_alpha": best_alpha,
        "val": best_val_metrics,
        "test": test_metrics,
        "grid": grid_log,
        "n_train": int(x_tr.shape[0]),
        "n_val": int(x_va.shape[0]),
        "n_test": int(x_te.shape[0]),
    }


def _encode_batch_strings(
    sequences: Sequence[str],
    modality: str,
    max_length: int,
    pad_to_multiple: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    mod_id = Modality.from_str(modality)
    rna = mod_id == Modality.RNA
    budget = max(4, max_length - 2)
    arrays = []
    for seq in sequences:
        base = encode_sequence(seq[:budget], to_rna=rna)
        arrays.append(np.concatenate([[CLS_ID], base, [SEP_ID]]).astype(np.int64))
    width = max(len(a) for a in arrays)
    width = -(-width // max(1, pad_to_multiple)) * max(1, pad_to_multiple)
    ids = torch.full((len(arrays), width), PAD_ID, dtype=torch.long)
    for row, arr in enumerate(arrays):
        ids[row, : len(arr)] = torch.from_numpy(arr)
    mask = ids.ne(PAD_ID)
    mod = torch.where(mask, torch.full_like(ids, mod_id), torch.zeros_like(ids))
    strand = torch.where(mask, torch.full_like(ids, Strand.UNKNOWN), torch.zeros_like(ids))
    return {
        "input_ids": ids.to(device),
        "attention_mask": mask.to(device),
        "modality": mod.to(device),
        "strand": strand.to(device),
    }


@torch.no_grad()
def evaluate_rc_symmetry(
    model: HelixModel,
    sequences: Sequence[str],
    modality: str,
    data_config: DataConfig,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> dict[str, float]:
    """Measure pooled representation invariance and router boundary symmetry under RC."""
    model.eval()
    cos_vals, rel_l2_vals, bnd_f1_vals, cr_vals = [], [], [], []
    comp = model.rc_complement.to(device)  # type: ignore[union-attr]
    sflip = model.rc_strand_flip.to(device)  # type: ignore[union-attr]
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        batch = _encode_batch_strings(
            chunk, modality, data_config.max_length, data_config.pad_to_multiple, device
        )
        rc_view = reverse_complement_view(
            batch["input_ids"],
            batch["attention_mask"],
            batch["modality"],
            batch["strand"],
            flip_special_strand=True,
            complement=comp,
            strand_flip=sflip,
        )
        with inference_autocast(model, device):
            out_f = model(
                batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"]
            )
            out_r = model(
                rc_view.input_ids, batch["attention_mask"], rc_view.modality, rc_view.strand
            )
        zf = out_f.pooled.float()
        zr = out_r.pooled.float()
        cos = F.cosine_similarity(zf, zr, dim=-1)
        rel = (zf - zr).norm(dim=-1) / zf.norm(dim=-1).clamp_min(1e-8)
        cos_vals.extend(cos.cpu().tolist())
        rel_l2_vals.extend(rel.cpu().tolist())
        cr_vals.append(float(out_f.tokenizer.compression_ratio.detach().cpu()))

        # Compare interior boundaries of forward pass against mirrored boundaries of RC pass.
        partner = rc_view.edge_partner
        valid_edge = (partner >= 0) & batch["attention_mask"]
        bf = out_f.tokenizer.boundaries.bool()
        br = out_r.tokenizer.boundaries.bool().gather(1, partner.clamp_min(0))
        for row in range(bf.shape[0]):
            m = valid_edge[row]
            a, b = bf[row][m], br[row][m]
            tp = int((a & b).sum().item())
            denom = int(a.sum().item() + b.sum().item())
            bnd_f1_vals.append(2.0 * tp / denom if denom > 0 else 1.0)
    return {
        "n_sequences": float(len(cos_vals)),
        "pooled_rc_cosine_mean": float(np.mean(cos_vals)) if cos_vals else 0.0,
        "pooled_rc_cosine_min": float(np.min(cos_vals)) if cos_vals else 0.0,
        "pooled_rc_rel_l2_mean": float(np.mean(rel_l2_vals)) if rel_l2_vals else 0.0,
        "router_boundary_mirror_f1": float(np.mean(bnd_f1_vals)) if bnd_f1_vals else 0.0,
        "mean_compression_ratio": float(np.mean(cr_vals)) if cr_vals else 0.0,
    }


@torch.no_grad()
def evaluate_snp_sensitivity(
    model: HelixModel,
    sequences: Sequence[str],
    modality: str,
    data_config: DataConfig,
    device: torch.device,
    *,
    batch_size: int = 16,
    seed: int = 0,
) -> dict[str, float]:
    """Stress-test single-nucleotide sensitivity and dynamic boundary stability under 1-bp SNPs."""
    model.eval()
    rng = np.random.default_rng(seed)
    alphabet = ("A", "C", "G", "U") if modality.upper() == "RNA" else ("A", "C", "G", "T")
    mutated: list[str] = []
    positions: list[int] = []
    kept_orig: list[str] = []
    budget = max(4, data_config.max_length - 2)
    for seq in sequences:
        s = seq[:budget].upper()
        if len(s) < 10:
            continue
        pos = len(s) // 2
        orig_ch = s[pos]
        alts = [b for b in alphabet if b != orig_ch]
        new_ch = alts[int(rng.integers(0, len(alts)))]
        mutated.append(s[:pos] + new_ch + s[pos + 1 :])
        kept_orig.append(s)
        positions.append(pos + 1)  # +1 for leading [CLS]

    local_rel, pooled_rel, pooled_cos, bnd_flip_rates, cr_vals = [], [], [], [], []
    for start in range(0, len(kept_orig), batch_size):
        b_orig = _encode_batch_strings(
            kept_orig[start : start + batch_size],
            modality,
            data_config.max_length,
            data_config.pad_to_multiple,
            device,
        )
        b_mut = _encode_batch_strings(
            mutated[start : start + batch_size],
            modality,
            data_config.max_length,
            data_config.pad_to_multiple,
            device,
        )
        with inference_autocast(model, device):
            o1 = model(b_orig["input_ids"], b_orig["attention_mask"], b_orig["modality"], b_orig["strand"])
            o2 = model(b_mut["input_ids"], b_mut["attention_mask"], b_mut["modality"], b_mut["strand"])
        h1, h2 = o1.hidden.float(), o2.hidden.float()
        z1, z2 = o1.pooled.float(), o2.pooled.float()
        mask = b_orig["attention_mask"]
        cr_vals.append(float(o1.tokenizer.compression_ratio.detach().cpu()))
        pcos = F.cosine_similarity(z1, z2, dim=-1)
        prel = (z1 - z2).norm(dim=-1) / z1.norm(dim=-1).clamp_min(1e-8)
        pooled_cos.extend(pcos.cpu().tolist())
        pooled_rel.extend(prel.cpu().tolist())

        b1, b2 = o1.tokenizer.boundaries.bool(), o2.tokenizer.boundaries.bool()
        for row, p_idx in enumerate(positions[start : start + batch_size]):
            dh = (h1[row, p_idx] - h2[row, p_idx]).norm() / h1[row, p_idx].norm().clamp_min(1e-8)
            local_rel.append(float(dh.cpu()))
            m = mask[row]
            flips = float((b1[row][m] != b2[row][m]).float().mean().cpu())
            bnd_flip_rates.append(flips)

    return {
        "n_mutations": float(len(local_rel)),
        "local_hidden_rel_delta_mean": float(np.mean(local_rel)) if local_rel else 0.0,
        "pooled_rel_delta_mean": float(np.mean(pooled_rel)) if pooled_rel else 0.0,
        "pooled_1bp_cosine_mean": float(np.mean(pooled_cos)) if pooled_cos else 0.0,
        "boundary_flip_rate_mean": float(np.mean(bnd_flip_rates)) if bnd_flip_rates else 0.0,
        "mean_compression_ratio": float(np.mean(cr_vals)) if cr_vals else 0.0,
    }


@torch.no_grad()
def _extract_token_structure(
    model: HelixModel,
    dataset: HelixDataset,
    data_config: DataConfig,
    device: torch.device,
    batch_size: int = 8,
    max_tokens: int = 60000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-nucleotide hidden states and 3-state structure labels (subsampled)."""
    model.eval()
    collator = Collator(data_config.pad_to_multiple)
    xs, ys = [], []
    total = 0
    for start in range(0, len(dataset), batch_size):
        batch = collator([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
        if "structure" not in batch:
            continue
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        with inference_autocast(model, device):
            out = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch.get("modality"),
                batch.get("strand"),
                batch.get("aux_tracks"),
            )
        valid = batch["structure"].ne(IGNORE_INDEX) & batch["attention_mask"].bool()
        if bool(valid.any()):
            xs.append(out.hidden[valid].float().cpu().numpy())
            ys.append(batch["structure"][valid].cpu().numpy())
            total += int(valid.sum().item())
            if total >= max_tokens * 2:
                break
    if not xs:
        hdim = model.config.backbone.hidden_size
        return np.empty((0, hdim), dtype=np.float32), np.empty((0,), dtype=np.int64)
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    if x_all.shape[0] > max_tokens:
        rng = np.random.default_rng(seed)
        keep = rng.choice(x_all.shape[0], size=max_tokens, replace=False)
        x_all, y_all = x_all[keep], y_all[keep]
    return x_all, y_all


def evaluate_token_structure_probe(
    model: HelixModel,
    train_ds: HelixDataset,
    test_ds: HelixDataset,
    data_config: DataConfig,
    device: torch.device,
    *,
    batch_size: int = 8,
    max_tokens: int = 60000,
    seed: int = 0,
) -> dict[str, float]:
    """Per-base frozen linear probe on 3-state RNA secondary structure labels."""
    from sklearn.linear_model import LogisticRegression

    x_tr, y_tr = _extract_token_structure(
        model, train_ds, data_config, device, batch_size=batch_size, max_tokens=max_tokens, seed=seed
    )
    x_te, y_te = _extract_token_structure(
        model, test_ds, data_config, device, batch_size=batch_size, max_tokens=max_tokens, seed=seed
    )
    if x_tr.size == 0 or x_te.size == 0 or np.unique(y_tr).size < 2:
        return {}
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_tr)
    y_pred = clf.predict(x_te)
    y_prob = clf.predict_proba(x_te)
    out = classification_metrics(y_te, y_pred, y_prob, ["accuracy", "mcc", "macro_f1", "auroc"])
    out["n_train_tokens"] = float(x_tr.shape[0])
    out["n_test_tokens"] = float(x_te.shape[0])
    return out


class SequenceRegressor(nn.Module):
    """Encoder + masked mean pooling + dropout + linear scalar regression head.

    Mirrors :class:`helix.baselines.hf.SequenceClassifier` (including Caduceus RCPS
    forward/RC channel averaging and ``hyena``/``caduceus`` maskless calls) so every
    model family (HELIX, Hugging Face, LDARNet) shares an identical regression head.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        *,
        kind: str = "helix",
        rcps: bool = False,
        dropout: float = 0.1,
        encoder_grad: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.kind = kind
        self.hidden_size = int(hidden_size)
        self.rcps = bool(rcps)
        self.encoder_grad = bool(encoder_grad)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.hidden_size, 1)

    def train(self, mode: bool = True) -> SequenceRegressor:
        super().train(mode)
        if not self.encoder_grad:
            self.encoder.eval()
        return self

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        from helix.baselines.hf import last_hidden_state

        if self.kind in {"hyena", "caduceus"}:
            out = self.encoder(input_ids=input_ids)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return last_hidden_state(out)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        import contextlib

        from helix.baselines.hf import masked_mean

        with contextlib.nullcontext() if self.encoder_grad else torch.no_grad():
            hidden = self.encode(input_ids, attention_mask)
        if self.rcps:
            half = hidden.shape[-1] // 2
            fwd = hidden[..., :half]
            rc = torch.flip(hidden[..., half:], dims=[1, 2])
            pred = (
                self.head(self.drop(masked_mean(fwd, attention_mask)))
                + self.head(self.drop(masked_mean(rc, attention_mask)))
            ) / 2.0
            return pred.squeeze(-1)
        return self.head(self.drop(masked_mean(hidden, attention_mask))).squeeze(-1)


@torch.no_grad()
def extract_encoder_embeddings(
    encoder: nn.Module,
    collate,
    sequences: Sequence[str],
    device: torch.device,
    *,
    kind: str = "helix",
    rcps: bool = False,
    batch_size: int = 32,
    amp: bool = True,
) -> np.ndarray:
    """Extract L2-unnormalized masked-mean pooled embeddings for any encoder family."""
    import contextlib

    from helix.baselines.hf import last_hidden_state, masked_mean

    encoder.eval()
    use_amp = bool(amp and device.type == "cuda")
    ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16))
        if use_amp
        else contextlib.nullcontext
    )
    chunks: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = collate(sequences[start : start + batch_size])
        batch = {k: v.to(device) for k, v in batch.items()}
        with ctx():
            if kind in {"hyena", "caduceus"}:
                out = encoder(input_ids=batch["input_ids"])
            else:
                out = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            hidden = last_hidden_state(out)
            if rcps:
                half = hidden.shape[-1] // 2
                fwd = masked_mean(hidden[..., :half], batch["attention_mask"])
                rc = masked_mean(torch.flip(hidden[..., half:], dims=[1, 2]), batch["attention_mask"])
                pooled = 0.5 * (fwd + rc)
            else:
                pooled = masked_mean(hidden, batch["attention_mask"])
        chunks.append(pooled.float().cpu().numpy())
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def predict_regression(
    model: nn.Module,
    collate,
    sequences: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 32,
    amp: bool = True,
) -> np.ndarray:
    """Batched scalar regression predictions for any model taking ``**collate(chunk)``."""
    import contextlib

    model.eval()
    use_amp = bool(amp and device.type == "cuda")
    ctx = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.float16))
        if use_amp
        else contextlib.nullcontext
    )
    preds: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = collate(sequences[start : start + batch_size])
        batch = {k: v.to(device) for k, v in batch.items()}
        with ctx():
            out = model(**batch)
        preds.append(out.float().reshape(-1).cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float32)


def fit_regression_model(
    model: nn.Module,
    collate,
    train_seqs: Sequence[str],
    y_train: np.ndarray,
    val_seqs: Sequence[str],
    y_val: np.ndarray,
    test_seqs: Sequence[str],
    y_test: np.ndarray,
    device: torch.device,
    *,
    max_steps: int = 1200,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 5e-5,
    head_lr: float = 1e-3,
    eval_every: int = 200,
    patience: int = 4,
    amp: bool = True,
    seed: int = 0,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    loss_fn: str = "mse",
) -> dict[str, Any]:
    """Fine-tune a sequence regressor with target z-scoring and val-Spearman early stopping."""
    import contextlib
    import copy

    from helix.utils.seeding import seed_everything

    seed_everything(seed)
    model.to(device)

    y_tr = np.asarray(y_train, dtype=np.float32).ravel()
    y_va = np.asarray(y_val, dtype=np.float32).ravel()
    y_te = np.asarray(y_test, dtype=np.float32).ravel()
    mu = float(y_tr.mean())
    sigma = float(y_tr.std())
    if not math.isfinite(sigma) or sigma < 1e-8:
        sigma = 1.0
    y_tr_norm = (y_tr - mu) / sigma

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "head" in n]
    body_params = [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n]
    param_groups = []
    if body_params:
        param_groups.append({"params": body_params, "lr": lr, "weight_decay": weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    if not param_groups:
        raise ValueError("fit_regression_model: model has no trainable parameters")

    optimizer = torch.optim.AdamW(param_groups)
    warmup = max(1, min(100, max_steps // 10))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / float(max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_scale)
    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.SmoothL1Loss() if loss_fn == "smooth_l1" else nn.MSELoss()

    rng = np.random.default_rng(seed)
    n_train = len(train_seqs)
    order = rng.permutation(n_train)
    cursor = 0

    def _next_batch() -> tuple[list[str], torch.Tensor]:
        nonlocal order, cursor
        if cursor + batch_size > n_train:
            order = rng.permutation(n_train)
            cursor = 0
        idx = order[cursor : cursor + batch_size]
        cursor += batch_size
        return [train_seqs[int(i)] for i in idx], torch.from_numpy(y_tr_norm[idx]).to(device)

    best_score = -math.inf
    best_step = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float]] = []
    steps_run = 0
    eval_bs = 8 if batch_size <= 4 else max(32, 2 * batch_size)

    for step in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(max(1, grad_accum)):
            seqs_b, targets_b = _next_batch()
            batch = {k: v.to(device) for k, v in collate(seqs_b).items()}
            ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if use_amp
                else contextlib.nullcontext()
            )
            with ctx:
                pred = model(**batch).reshape(-1)
                loss = criterion(pred, targets_b) / float(max(1, grad_accum))
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().cpu())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], grad_clip
        )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        steps_run = step

        if step % eval_every == 0 or step == max_steps:
            val_pred_norm = predict_regression(
                model, collate, val_seqs, device, batch_size=eval_bs, amp=amp
            )
            val_pred = val_pred_norm * sigma + mu
            vm = regression_metrics(y_va, val_pred)
            score = vm["spearman"] if math.isfinite(vm["spearman"]) else -vm["mse"]
            history.append({"step": float(step), "train_loss": step_loss, **vm})
            if score > best_score:
                best_score = score
                best_step = step
                best_val_metrics = vm
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)

    test_pred_norm = predict_regression(
        model, collate, test_seqs, device, batch_size=eval_bs, amp=amp
    )
    test_pred = test_pred_norm * sigma + mu
    test_metrics = regression_metrics(y_te, test_pred)
    return {
        "val": best_val_metrics,
        "test": test_metrics,
        "best_step": best_step,
        "steps_run": steps_run,
        "train_target_mean": mu,
        "train_target_std": sigma,
        "n_train": int(len(train_seqs)),
        "n_val": int(len(val_seqs)),
        "n_test": int(len(test_seqs)),
        "history": history,
    }
