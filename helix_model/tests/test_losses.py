"""Loss terms: finiteness, ratio minimum at 1/N, and gradient-reversal direction."""

from __future__ import annotations

import pytest
import torch

from helix.losses.contrastive import info_nce, supervised_contrastive
from helix.losses.domain import (
    domain_adversarial_loss_with_diagnostics,
    vicreg_loss,
)
from helix.losses.ratio import ratio_loss
from helix.model.grl import grad_reverse


def test_info_nce_finite_and_lower_for_aligned_views():
    torch.manual_seed(0)
    z1 = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    aligned = info_nce(z1, z1.clone(), 0.1)  # identical views -> easy
    misaligned = info_nce(z1, torch.nn.functional.normalize(torch.randn(8, 16), dim=-1), 0.1)
    assert torch.isfinite(aligned) and torch.isfinite(misaligned)
    assert aligned < misaligned


def test_supcon_pulls_same_label():
    torch.manual_seed(0)
    feats = torch.nn.functional.normalize(torch.randn(12, 16), dim=-1)
    labels = torch.tensor([0, 1, 2] * 4)
    valid = torch.ones(12, dtype=torch.bool)
    loss = supervised_contrastive(feats, labels, 0.1, valid)
    assert torch.isfinite(loss) and loss > 0


def test_ratio_loss_minimised_at_target():
    n = 4.0
    b, length = 2, 100

    def loss_for(pbar):
        prob = torch.full((b, length), pbar)
        hard = (prob >= 0.5).float()
        mask = torch.ones(b, length, dtype=torch.bool)
        return float(ratio_loss(hard, prob, mask, n))

    at_target = loss_for(1.0 / n)
    too_few = loss_for(0.02)
    too_many = loss_for(0.9)
    assert at_target < too_few
    assert at_target < too_many


def test_grad_reverse_flips_sign():
    x = torch.randn(4, 8, requires_grad=True)
    y = grad_reverse(x, lambd=2.0).sum()
    y.backward()
    # d/dx of sum(x) is +1; reversal with lambda=2 makes it -2.
    assert torch.allclose(x.grad, torch.full_like(x.grad, -2.0))


def test_vicreg_positive_and_finite():
    torch.manual_seed(0)
    z1 = torch.randn(16, 8)
    z2 = z1 + 0.01 * torch.randn(16, 8)
    loss = vicreg_loss(z1, z2)
    assert torch.isfinite(loss) and loss >= 0


def test_motif_targets_stay_curated_until_labels_are_absent(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    out = model(
        batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"]
    )
    curated = compute_composite_loss(
        out,
        batch,
        tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert curated.statuses["motif"] == "active_curated"
    assert curated.terms["motif_active"] == 1.0
    assert curated.terms["motif_skipped"] == 0.0

    unlabeled = dict(batch)
    unlabeled.pop("motif_labels")
    unlabeled.pop("has_motif_labels", None)
    weak = compute_composite_loss(
        out,
        unlabeled,
        tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert weak.statuses["motif"] == "active_weak_activation"
    from helix.losses.motif import weak_presence_targets

    # Weak targets are the per-window top-k filters (not "fired anywhere"), detached.
    weak_targets = weak_presence_targets(out.motif_activations, tiny_config.loss.motif_weak_top_k)
    assert not weak_targets.requires_grad
    assert float(weak.terms["motif_target_pos_frac"]) == pytest.approx(float(weak_targets.mean()))


def test_inert_domain_objective_is_reported(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    out = model(
        batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"]
    )
    skipped_batch = dict(batch)
    skipped_batch["function"] = torch.zeros_like(batch["function"])
    skipped_batch["domain"] = torch.zeros_like(batch["domain"])
    skipped = compute_composite_loss(
        out,
        skipped_batch,
        tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert skipped.statuses["dom"] == "skipped_no_multidomain_stratum"
    assert skipped.terms["dom_active"] == 0.0
    assert skipped.terms["dom_skipped"] == 1.0
    assert "dom" not in skipped.terms
    assert skipped.terms["dom_skipped_strata"] >= 1


def test_conditional_domain_loss_never_falls_back_to_global_alignment():
    logits = torch.randn(4, 2, requires_grad=True)
    domains = torch.tensor([0, 0, 1, 1])
    functions = torch.tensor([0, 0, 1, 1])
    loss, active, skipped = domain_adversarial_loss_with_diagnostics(
        logits, domains, functions, conditional=True
    )
    assert active == 0
    assert skipped == 2
    assert loss.item() == 0.0

    mixed_domains = torch.tensor([0, 1, 0, 0])
    loss, active, skipped = domain_adversarial_loss_with_diagnostics(
        logits, mixed_domains, functions, conditional=True
    )
    assert active == 1
    assert skipped == 1
    assert torch.isfinite(loss) and loss > 0

    out_of_range = torch.tensor([0, 4, 1, 4])
    loss, active, skipped = domain_adversarial_loss_with_diagnostics(
        logits, out_of_range, functions, conditional=True
    )
    assert active == 0
    assert skipped == 2
    assert loss.item() == 0.0


def test_supcon_without_labeled_pairs_is_reported_skipped(model, batch, tiny_config):
    from helix.losses.composite import compute_composite_loss

    unlabeled = dict(batch)
    unlabeled["has_function"] = torch.zeros_like(batch["has_function"])
    unlabeled["function"] = torch.full_like(batch["function"], -1)
    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    loss = compute_composite_loss(
        out, unlabeled, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert loss.statuses["supcon"] == "skipped_no_labeled_pairs"
    assert "supcon" not in loss.terms
    assert loss.terms["supcon_skipped"] == 1.0

    mismatched = dict(batch)
    width = out.presence_logits.shape[-1] + 3
    mismatched["motif_labels"] = torch.zeros(batch["input_ids"].shape[0], width)
    mismatched["has_motif_labels"] = torch.ones(batch["input_ids"].shape[0], dtype=torch.bool)
    loss = compute_composite_loss(
        out, mismatched, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
    )
    assert loss.statuses["motif"] == "skipped_dimension_mismatch"
    assert loss.terms["motif_skipped"] == 1.0


def test_vicreg_uses_raw_projector_outputs(model, batch, tiny_config):
    """Unit vectors cannot reach VICReg's unit-std target, so it must see raw outputs."""
    from helix.losses.composite import compute_composite_loss

    tiny_config.loss.lambda_vicreg = 1.0
    model.eval()  # deterministic forward passes for the two positive-view calls
    out = model(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    _, p_pos = model.embed_sequence(
        batch["pos_input_ids"], batch["pos_attention_mask"], batch["pos_modality"],
        batch["pos_strand"], normalize=False,
    )
    _, z_pos = model.embed_sequence(
        batch["pos_input_ids"], batch["pos_attention_mask"], batch["pos_modality"],
        batch["pos_strand"],
    )
    assert torch.allclose(out.embedding, torch.nn.functional.normalize(out.projection, dim=-1))
    assert torch.allclose(z_pos, torch.nn.functional.normalize(p_pos, dim=-1))
    loss = compute_composite_loss(
        out, batch, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression,
        z_pos=z_pos, p_pos=p_pos,
    )
    expected = vicreg_loss(
        out.projection, p_pos,
        tiny_config.loss.vicreg_sim_coeff,
        tiny_config.loss.vicreg_std_coeff,
        tiny_config.loss.vicreg_cov_coeff,
    )
    assert loss.statuses["vicreg"] == "active"
    assert abs(loss.terms["vicreg"] - float(expected.detach())) < 1e-5
    # Without the raw positive view VICReg is skipped, never run on unit vectors.
    loss = compute_composite_loss(
        out, batch, tiny_config.loss,
        target_compression=tiny_config.model.tokenizer.target_compression, z_pos=z_pos,
    )
    assert loss.statuses["vicreg"] == "skipped_missing_inputs"


def test_vicreg_variance_target_is_reachable_for_raw_outputs():
    generator = torch.Generator().manual_seed(0)
    spread = torch.randn(64, 16, generator=generator) * 3.0
    unit = torch.nn.functional.normalize(spread, dim=-1)
    # Identical views: invariance is zero, so only variance and covariance remain.
    raw_var = vicreg_loss(spread, spread, sim_coeff=0.0, std_coeff=1.0, cov_coeff=0.0)
    unit_var = vicreg_loss(unit, unit, sim_coeff=0.0, std_coeff=1.0, cov_coeff=0.0)
    assert float(raw_var) < 1e-3
    assert float(unit_var) > 1.0
