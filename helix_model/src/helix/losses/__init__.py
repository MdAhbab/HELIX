"""Composite pre-training objective and its constituent loss terms."""

from __future__ import annotations

from helix.losses.composite import LossOutput, compute_composite_loss
from helix.losses.contrastive import info_nce, supervised_contrastive
from helix.losses.domain import domain_adversarial_loss, vicreg_loss
from helix.losses.mlm import mlm_accuracy, mlm_loss
from helix.losses.motif import motif_presence_loss
from helix.losses.ratio import ratio_loss
from helix.losses.rc_consistency import rc_consistency_loss
from helix.losses.struct import structure_loss

__all__ = [
    "LossOutput",
    "compute_composite_loss",
    "domain_adversarial_loss",
    "info_nce",
    "mlm_accuracy",
    "mlm_loss",
    "motif_presence_loss",
    "ratio_loss",
    "rc_consistency_loss",
    "structure_loss",
    "supervised_contrastive",
    "vicreg_loss",
]
