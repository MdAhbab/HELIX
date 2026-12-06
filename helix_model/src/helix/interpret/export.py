"""Motif export orchestration.

Given a trained model and a dataset, produces the interpretability artifacts under a
run's ``motifs/`` directory:

* ``filters.meme``  -- the conv filters read directly as log-odds PWMs (probabilities),
* ``seqlets.meme``  -- data-driven PWMs aggregated from high-activation seqlets,
* ``motif_metrics.json`` -- per-filter consensus, information content, activation
  frequency, attribution importance, and seqlet counts,
* an optional TOMTOM command for matching against a reference database.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from helix.config.schema import DataConfig
from helix.data.collate import Collator
from helix.data.dataset import HelixDataset
from helix.interpret.attribution import contribution_scores
from helix.interpret.pwm import PWM, tomtom_command, write_meme
from helix.interpret.seqlets import aggregate_to_pwm, extract_seqlets
from helix.model.helix import HelixModel


def _collect_activations(model, dataset, data_config, device, max_examples):
    collator = Collator(data_config.pad_to_multiple)
    acts, ids, masks = [], [], []
    n = min(max_examples, len(dataset))
    with torch.no_grad():
        for start in range(0, n, 16):
            batch = collator([dataset[i] for i in range(start, min(start + 16, n))])
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            modality = batch["modality"].to(device) if "modality" in batch else None
            one_hot = model.one_hot_acgt(input_ids)
            a, _, _ = model.motif_module(one_hot, attn.bool(), modality)
            acts.append(a.cpu().numpy())
            ids.append(input_ids.cpu().numpy())
            masks.append(attn.cpu().numpy().astype(bool))
    if not acts:
        return None, None, None
    # Pad to a common length before concatenation.
    max_len = max(a.shape[1] for a in acts)
    def pad(arr, val):
        out = []
        for x in arr:
            if x.shape[1] < max_len:
                pad_width = [(0, 0), (0, max_len - x.shape[1])] + [(0, 0)] * (x.ndim - 2)
                x = np.pad(x, pad_width, constant_values=val)
            out.append(x)
        return np.concatenate(out, axis=0)
    return pad(acts, 0.0), pad(ids, 0), pad(masks, False)


def export_motifs(
    model: HelixModel,
    dataset: HelixDataset,
    out_dir: str | Path,
    data_config: DataConfig,
    device,
    *,
    max_examples: int = 128,
    seqlet_width: int | None = None,
    reference_db: str = "JASPAR2022_CORE.meme",
) -> dict:
    """Run the full motif-export pipeline and return a summary dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    mm = model.motif_module
    width = seqlet_width or mm.config.filter_width

    # (1) Direct filter PWMs (each filter IS a PWM). A database-primed filter is
    # named after the motif it started from: MOTIF filter_<i>__<motif id> <name>.
    filter_probs = mm.pwm_probabilities().detach().cpu().numpy()  # (K, w, 4)
    sources = _filter_sources(mm, filter_probs.shape[0])
    filter_pwms = [
        PWM(
            name=_filter_name(i, sources[i]),
            probs=filter_probs[i],
            nsites=20,
            meta={"alt": sources[i]["name"]} if sources[i].get("motif_id") else {},
        )
        for i in range(filter_probs.shape[0])
    ]
    write_meme(filter_pwms, out_dir / "filters.meme")

    # (2) Data-driven seqlet PWMs.
    acts, ids, masks = _collect_activations(model, dataset, data_config, device, max_examples)
    seqlet_pwms: list[PWM] = []
    seqlet_counts: dict[int, int] = {}
    activation_freq: dict[int, float] = {}
    if acts is not None:
        seqlets = extract_seqlets(acts, ids, masks, width=width)
        for f, windows in seqlets.items():
            seqlet_counts[f] = len(windows)
            activation_freq[f] = float((acts[:, :, f] > 0).mean())
            pwm = aggregate_to_pwm(windows, name=f"seqlet_{f}", width=width)
            if pwm is not None:
                seqlet_pwms.append(pwm)
    if seqlet_pwms:
        write_meme(seqlet_pwms, out_dir / "seqlets.meme")

    # (3) Attribution importance on a small sample.
    importance = _attribution_importance(model, dataset, data_config, device)

    # (4) Per-filter metrics.
    ic = mm.information_content.detach().cpu().numpy()
    consensus = mm.consensus_strings()
    metrics = {
        "n_filters": len(filter_pwms),
        "n_seqlet_motifs": len(seqlet_pwms),
        "filters": [
            {
                "index": i,
                "name": filter_pwms[i].name,
                "init_source": sources[i],
                "consensus": consensus[i],
                "information_content": float(ic[i]),
                "activation_frequency": activation_freq.get(i, 0.0),
                "n_seqlets": seqlet_counts.get(i, 0),
                "attribution_importance": float(importance[i]) if importance is not None else 0.0,
            }
            for i in range(len(filter_pwms))
        ],
        "tomtom_command": tomtom_command(str(out_dir / "filters.meme"), reference_db),
    }
    with (out_dir / "motif_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def _filter_sources(motif_module, n_filters: int) -> list[dict]:
    """Per-filter origin records; random when the bank was not database-primed."""
    sources = getattr(motif_module, "filter_sources", None) or []
    by_index = {int(item["filter"]): item for item in sources if "filter" in item}
    return [by_index.get(i, {"filter": i, "source": "random"}) for i in range(n_filters)]


def _filter_name(index: int, source: dict) -> str:
    motif_id = source.get("motif_id")
    if not motif_id:
        return f"filter_{index}"
    return f"filter_{index}__{str(motif_id).replace(' ', '_')}"


def _attribution_importance(model, dataset, data_config, device, n: int = 16):
    if len(dataset) == 0:
        return None
    collator = Collator(data_config.pad_to_multiple)
    batch = collator([dataset[i] for i in range(min(n, len(dataset)))])
    input_ids = batch["input_ids"].to(device)
    attn = batch["attention_mask"].to(device)
    phi, _ = contribution_scores(model, input_ids, attn)
    return phi.abs().mean(dim=(0, 1)).detach().cpu().numpy()  # (K,)
