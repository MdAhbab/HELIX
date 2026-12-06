"""PEFT: LoRA injection/freezing, zero-init delta, orthogonality, EWC, isolation."""

from __future__ import annotations

import torch

from helix.peft.ewc import FisherEWC, compute_diagonal_fisher
from helix.peft.lora import (
    adapter_named_parameters,
    add_adapter,
    freeze_base_model,
    inject_lora,
    iter_lora,
    set_active_adapter,
    trainable_parameter_fraction,
)
from helix.peft.orthogonality import orthogonality_loss


def test_inject_lora_wraps_and_freezes(model):
    wrapped = inject_lora(model, ["qkv", "proj", "gate_proj", "up_proj", "down_proj", "in_proj", "out_proj"])
    assert len(wrapped) > 0
    freeze_base_model(model)
    # Every base parameter is frozen.
    for m in iter_lora(model):
        assert all(not p.requires_grad for p in m.base.parameters())


def test_fresh_adapter_is_identity(model, batch):
    inject_lora(model, ["qkv", "gate_proj", "up_proj", "down_proj"])
    freeze_base_model(model)
    model.eval()
    with torch.no_grad():
        base_pooled, _ = model.embed_sequence(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
        add_adapter(model, "t0", rank=4, alpha=8.0, dropout=0.0)
        set_active_adapter(model, "t0")
        adapted_pooled, _ = model.embed_sequence(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
    # B is zero-init so a fresh adapter's delta is exactly zero.
    assert torch.allclose(base_pooled, adapted_pooled, atol=1e-6)


def test_trainable_fraction_small(model):
    inject_lora(model, ["qkv", "gate_proj", "up_proj", "down_proj", "in_proj", "out_proj"])
    freeze_base_model(model)
    add_adapter(model, "t0", rank=4, alpha=8.0, dropout=0.0)
    frac = trainable_parameter_fraction(model)
    assert 0.0 < frac < 0.2  # only the adapters are trainable


def test_orthogonality_loss_nonnegative(model):
    inject_lora(model, ["qkv", "gate_proj"])
    freeze_base_model(model)
    add_adapter(model, "a", 4, 8.0, 0.0)
    add_adapter(model, "b", 4, 8.0, 0.0)
    # Give adapters non-trivial A so the penalty is meaningful.
    for m in iter_lora(model):
        for name in ("a", "b"):
            if name in m.adapters:
                m.adapters[name].A.data.normal_()
    loss = orthogonality_loss(model, "b", ["a"])
    assert loss.item() >= 0


def test_mixture_prediction_can_disagree_with_the_argmax_expert():
    from helix.peft.router import mixture_class_logits

    weights = torch.tensor([[0.6, 0.4]])
    head_logits = [
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([[0.0, 3.0]]),
    ]
    mixed = mixture_class_logits(weights, head_logits)
    assert int(mixed.argmax(dim=-1)) == 1
    assert int(weights.argmax(dim=-1)) == 0


def test_ewc_penalty_grows_with_drift(model, batch):
    inject_lora(model, ["qkv", "gate_proj"])
    freeze_base_model(model)
    add_adapter(model, "t0", 4, 8.0, 0.0)
    set_active_adapter(model, "t0")
    named = adapter_named_parameters(model, "t0")

    def loss_fn():
        for m in iter_lora(model):
            if "t0" in m.adapters:
                m.adapters["t0"].A.data.normal_()
        pooled, _ = model.embed_sequence(batch["input_ids"], batch["attention_mask"], batch["modality"], batch["strand"])
        return pooled.pow(2).mean()

    fisher = compute_diagonal_fisher(named, loss_fn, n_batches=2)
    ewc = FisherEWC()
    ewc.register_task(named, fisher)
    p0 = ewc.penalty(named)
    for p in named.values():
        p.data += 1.0  # drift
    p1 = ewc.penalty(named)
    assert p1 >= p0


def test_inject_lora_skips_fused_mamba_modules():
    """mamba-ssm reads in_proj/out_proj weights directly, so they stay unwrapped."""

    class FusedMamba(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = torch.nn.Linear(4, 8)
            self.out_proj = torch.nn.Linear(8, 4)

    FusedMamba.__module__ = "mamba_ssm.modules.mamba_simple"

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mamba = FusedMamba()
            self.qkv = torch.nn.Linear(4, 12)

    block = Block()
    wrapped = inject_lora(block, ["qkv", "in_proj", "out_proj"])
    assert wrapped == ["qkv"]
    assert isinstance(block.mamba.in_proj, torch.nn.Linear)
