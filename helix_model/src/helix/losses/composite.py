"""Composite pre-training objective.

    L = L_MLM + λ1 L_NCE + λ2 L_SupCon + λ3 L_dom + λ4 L_motif
        + λ5 L_ratio + λ6 L_struct  (+ VICReg anti-collapse, + RC-consistency)
        (+ SIGReg, + latent prediction, + per-base region teacher; off by default)

Every term is independently weighted (:class:`LossConfig`) and can be further scaled
per curriculum stage via ``scales``. Terms whose required inputs are absent (no
positive view, no function labels, no structure labels) are skipped cleanly so the
same objective serves every stage and dataset.

The objective adds no device-to-host syncs. Decisions that depend only on labels
(which terms are active, which domain strata exist) are made on CPU label tensors:
``batch["host"]`` when the trainer provides it, otherwise the batch tensors
themselves. Numeric terms are returned as detached tensors; callers convert them to
Python numbers only when they log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from helix.config.schema import LossConfig
from helix.data.masking import IGNORE_INDEX
from helix.losses.contrastive import info_nce, supervised_contrastive
from helix.losses.domain import domain_adversarial_loss_with_diagnostics, vicreg_loss
from helix.losses.latent import latent_prediction_loss
from helix.losses.mlm import mlm_loss
from helix.losses.motif import motif_presence_loss, weak_presence_targets
from helix.losses.ratio import ratio_loss
from helix.losses.rc_consistency import rc_consistency_loss
from helix.losses.sigreg import sigreg_loss
from helix.losses.struct import structure_loss
from helix.model.helix import HelixOutput
from helix.vocab import Modality

Term = torch.Tensor | float


def _has_labeled_pair(labels: torch.Tensor, valid: torch.Tensor | None) -> bool:
    """True when at least two labeled samples share a label (SupCon has a positive).

    Pass CPU tensors; on a CUDA tensor this check would sync with the device.
    """
    selected = labels if valid is None else labels[valid.bool()]
    if selected.numel() < 2:
        return False
    _, counts = torch.unique(selected, return_counts=True)
    return bool((counts >= 2).any())


def terms_to_floats(terms: dict[str, Any]) -> dict[str, Any]:
    """Read tensor-valued terms back as Python floats with a single device sync.

    Non-tensor values (counts, flags, learning rate) are returned unchanged.
    """
    tensors = {k: v for k, v in terms.items() if isinstance(v, torch.Tensor)}
    out = {k: v for k, v in terms.items() if not isinstance(v, torch.Tensor)}
    if tensors:
        values = torch.stack([v.detach().float().reshape(()) for v in tensors.values()])
        out.update(zip(tensors, values.cpu().tolist(), strict=True))
    return {k: out[k] for k in terms}


@dataclass
class LossOutput:
    total: torch.Tensor
    # Detached 0-d tensors for numeric terms; Python floats for host-side counts/flags.
    terms: dict[str, Term] = field(default_factory=dict)
    statuses: dict[str, str] = field(default_factory=dict)


def compute_composite_loss(
    out: HelixOutput,
    batch: dict,
    config: LossConfig,
    *,
    target_compression: float,
    z_pos: torch.Tensor | None = None,
    p_pos: torch.Tensor | None = None,
    z_rc: torch.Tensor | None = None,
    scales: dict[str, float] | None = None,
    step: int = 0,
    jepa_target: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> LossOutput:
    """``step`` seeds SIGReg's random directions; ``jepa_target`` is the stop-gradient
    (hidden, pooled) of the clean batch (:meth:`HelixModel.latent_targets`)."""
    scales = scales or {}
    host = batch.get("host") or {}

    def weight(name: str) -> float:
        return getattr(config, name) * scales.get(name, 1.0)

    def on_host(name: str) -> torch.Tensor | None:
        value = host.get(name, batch.get(name))
        return value.detach().cpu() if isinstance(value, torch.Tensor) else value

    total = out.pooled.sum() * 0.0  # grad-carrying zero on the right device/dtype
    terms: dict[str, Term] = {}
    statuses: dict[str, str] = {}

    # --- reconstruction ----------------------------------------------------------
    if weight("lambda_mlm") > 0 and out.mlm_logits is not None and "labels" in batch:
        l = mlm_loss(out.mlm_logits, batch["labels"])
        total = total + weight("lambda_mlm") * l
        terms["mlm"] = l.detach()
        statuses["mlm"] = "active"

    # --- instance contrast (InfoNCE) --------------------------------------------
    if weight("lambda_nce") > 0 and out.embedding is not None and z_pos is not None:
        l = info_nce(out.embedding, z_pos, config.nce_temperature)
        total = total + weight("lambda_nce") * l
        terms["nce"] = l.detach()
        statuses["nce"] = "active"

    # --- supervised contrast (function-aware) -----------------------------------
    if weight("lambda_supcon") > 0 and out.embedding is not None and "function" in batch:
        feats, labels = out.embedding, batch["function"]
        valid = batch.get("has_function")
        host_labels = on_host("function")
        host_valid = on_host("has_function")
        assert host_labels is not None
        if z_pos is not None:
            feats = torch.cat([feats, z_pos], dim=0)
            labels = torch.cat([labels, labels], dim=0)
            host_labels = torch.cat([host_labels, host_labels], dim=0)
            if valid is not None:
                valid = torch.cat([valid, valid], dim=0)
            if host_valid is not None:
                host_valid = torch.cat([host_valid, host_valid], dim=0)
        if _has_labeled_pair(host_labels, host_valid):
            l = supervised_contrastive(feats, labels, config.supcon_temperature, valid)
            total = total + weight("lambda_supcon") * l
            terms["supcon"] = l.detach()
            statuses["supcon"] = "active"
        else:
            # No function labels (e.g. raw FASTA): the loss would be a constant zero.
            statuses["supcon"] = "skipped_no_labeled_pairs"

    # --- domain-adversarial alignment -------------------------------------------
    if weight("lambda_dom") > 0 and out.domain_logits is not None and "domain" in batch:
        l, active_strata, skipped_strata = domain_adversarial_loss_with_diagnostics(
            out.domain_logits,
            batch["domain"],
            batch.get("function"),
            config.conditional_alignment,
            host_domain_labels=on_host("domain"),
            host_function_labels=on_host("function"),
        )
        terms["dom_active_strata"] = float(active_strata)
        terms["dom_skipped_strata"] = float(skipped_strata)
        if active_strata > 0:
            total = total + weight("lambda_dom") * l
            terms["dom"] = l.detach()
            statuses["dom"] = "active"
        else:
            statuses["dom"] = "skipped_no_multidomain_stratum"

    # --- VICReg anti-collapse ----------------------------------------------------
    # On the raw projector outputs (``p_pos`` is the positive view's raw output).
    if weight("lambda_vicreg") > 0 and out.projection is not None and p_pos is not None:
        l = vicreg_loss(
            out.projection, p_pos,
            config.vicreg_sim_coeff, config.vicreg_std_coeff, config.vicreg_cov_coeff,
        )
        total = total + weight("lambda_vicreg") * l
        terms["vicreg"] = l.detach()
        statuses["vicreg"] = "active"

    # --- SIGReg anti-collapse (LeJEPA) ---------------------------------------------
    # On the raw projector outputs of the batch and, when present, its positive view.
    if weight("lambda_sigreg") > 0 and out.projection is not None:
        views = out.projection if p_pos is None else torch.cat([out.projection, p_pos], dim=0)
        l = sigreg_loss(
            views, step, num_slices=config.sigreg_slices, knots=config.sigreg_knots,
            t_max=config.sigreg_t_max,
        )
        total = total + weight("lambda_sigreg") * l
        terms["sigreg"] = l.detach()
        statuses["sigreg"] = "active"

    # --- latent prediction (JEPA-style) ---------------------------------------------
    if (
        weight("lambda_jepa") > 0
        and out.latent_tokens is not None
        and out.latent_global is not None
        and jepa_target is not None
        and "labels" in batch
    ):
        target_hidden, target_pooled = jepa_target
        positions = batch["labels"].ne(IGNORE_INDEX)
        l, token_term, global_term = latent_prediction_loss(
            out.latent_tokens, target_hidden, positions, out.latent_global, target_pooled,
            global_weight=config.jepa_global_weight,
        )
        total = total + weight("lambda_jepa") * l
        terms["jepa"] = l.detach()
        terms["jepa_token"] = token_term
        terms["jepa_global"] = global_term
        statuses["jepa"] = "active"

    # --- motif specialisation ----------------------------------------------------
    if weight("lambda_motif") > 0 and out.presence_logits is not None:
        motif_targets = batch.get("motif_labels")
        sample_weight = None
        target_source = "curated"
        if (
            motif_targets is None
            and out.motif_activations is not None
            and out.motif_activations.shape[-1] == out.presence_logits.shape[-1]
        ):
            # Per-window top-k of the filter maxima (see weak_presence_targets).
            motif_targets = weak_presence_targets(
                out.motif_activations, config.motif_weak_top_k
            ).to(out.presence_logits.dtype)
            target_source = "weak_activation"
        if motif_targets is not None:
            labeled = batch.get("has_motif_labels")
            host_labeled = on_host("has_motif_labels")
            if host_labeled is not None and not bool(host_labeled.any()):
                motif_targets = None
            elif out.presence_logits.shape != motif_targets.shape:
                statuses["motif"] = "skipped_dimension_mismatch"
                motif_targets = None
            elif labeled is not None:
                sample_weight = labeled.to(out.presence_logits.dtype)
        if motif_targets is not None:
            l = motif_presence_loss(out.presence_logits, motif_targets, sample_weight)
            total = total + weight("lambda_motif") * l
            terms["motif"] = l.detach()
            # Fraction of positive targets; a constant 1.0 would mean an inert loss.
            if sample_weight is None:
                pos_frac = motif_targets.float().mean()
            else:
                pos_frac = (motif_targets * sample_weight.unsqueeze(-1)).sum() / (
                    sample_weight.sum().clamp_min(1.0) * motif_targets.shape[-1]
                )
            terms["motif_target_pos_frac"] = pos_frac.detach()
            statuses["motif"] = f"active_{target_source}"

    # --- compression-ratio control ----------------------------------------------
    if weight("lambda_ratio") > 0:
        tok = out.tokenizer
        l = ratio_loss(
            tok.boundary_gate,
            tok.boundary_prob,
            tok.input_mask,
            target_compression,
            ste_f=config.ratio_loss_ste_f,
            modality=batch.get("modality"),
            per_modality=config.per_modality_ratio_loss,
        )
        total = total + weight("lambda_ratio") * l
        terms["ratio"] = l.detach()
        statuses["ratio"] = "active"

    # --- optional RNA structure --------------------------------------------------
    if weight("lambda_struct") > 0 and out.struct_logits is not None and "structure" in batch:
        l = structure_loss(out.struct_logits, batch["structure"])
        total = total + weight("lambda_struct") * l
        terms["struct"] = l.detach()
        statuses["struct"] = "active"

    # --- per-base genomic-region teacher (annotated DNA windows) -------------------
    if weight("lambda_region") > 0 and out.region_logits is not None and "regions" in batch:
        l = structure_loss(out.region_logits, batch["regions"])  # per-position CE
        total = total + weight("lambda_region") * l
        terms["region"] = l.detach()
        statuses["region"] = "active"

    # --- reverse-complement consistency -----------------------------------------
    if weight("lambda_rc") > 0 and out.embedding is not None and z_rc is not None:
        rc_mask = None
        if config.rc_dna_only and "modality" in batch:
            attn = batch.get("attention_mask")
            dna_pos = batch["modality"].eq(Modality.DNA)
            if attn is not None:
                dna_pos = dna_pos & attn.bool()
            rc_mask = dna_pos.any(dim=1)
        l = rc_consistency_loss(out.embedding, z_rc, mask=rc_mask)
        total = total + weight("lambda_rc") * l
        terms["rc"] = l.detach()
        statuses["rc"] = "active"

    terms["total"] = total.detach()
    terms["compression_ratio"] = out.tokenizer.compression_ratio.detach()
    mod_tensor = batch.get("modality")
    if mod_tensor is not None:
        tok = out.tokenizer
        host_mod = on_host("modality")
        host_mask = on_host("attention_mask")
        assert host_mod is not None
        hm = host_mask.bool() if host_mask is not None else torch.ones_like(host_mod, dtype=torch.bool)
        row_cr = tok.input_mask.sum(dim=1).float() / tok.n_segments.float().clamp_min(1.0)
        if bool((host_mod.eq(Modality.DNA) & hm).any()):
            dna_rows = (mod_tensor.eq(Modality.DNA) & tok.input_mask).any(dim=1).float()
            terms["cr_dna"] = ((row_cr * dna_rows).sum() / dna_rows.sum().clamp_min(1.0)).detach()
        if bool((host_mod.eq(Modality.RNA) & hm).any()):
            rna_rows = (mod_tensor.eq(Modality.RNA) & tok.input_mask).any(dim=1).float()
            terms["cr_rna"] = ((row_cr * rna_rows).sum() / rna_rows.sum().clamp_min(1.0)).detach()
    configured = {
        "mlm": weight("lambda_mlm"),
        "nce": weight("lambda_nce"),
        "supcon": weight("lambda_supcon"),
        "dom": weight("lambda_dom"),
        "vicreg": weight("lambda_vicreg"),
        "motif": weight("lambda_motif"),
        "ratio": weight("lambda_ratio"),
        "struct": weight("lambda_struct"),
        "rc": weight("lambda_rc"),
        "sigreg": weight("lambda_sigreg"),
        "jepa": weight("lambda_jepa"),
        "region": weight("lambda_region"),
    }
    for name, configured_weight in configured.items():
        if name not in statuses:
            statuses[name] = (
                "disabled" if configured_weight <= 0 else "skipped_missing_inputs"
            )
    terms["configured_loss_count"] = float(sum(value > 0 for value in configured.values()))
    terms["active_loss_count"] = float(
        sum(status.startswith("active") for status in statuses.values())
    )
    terms["skipped_loss_count"] = float(
        sum(
            value > 0 and statuses[name].startswith("skipped")
            for name, value in configured.items()
        )
    )
    # Per-term flags travel with the numeric logs, so a configured objective that
    # was skipped cannot look like a loss that was optimized.
    for name, status in statuses.items():
        terms[f"{name}_active"] = 1.0 if status.startswith("active") else 0.0
        terms[f"{name}_skipped"] = 1.0 if status.startswith("skipped") else 0.0
    return LossOutput(total=total, terms=terms, statuses=statuses)
