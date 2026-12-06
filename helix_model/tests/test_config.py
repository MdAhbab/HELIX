"""Config loading, profile inheritance, and strict unknown-key rejection."""

from __future__ import annotations

import pytest

from helix.config import HelixConfig, load_config


@pytest.mark.parametrize("name", ["tiny", "research_16gb", "base_paper"])
def test_profiles_load(name):
    cfg = load_config(name)
    assert cfg.model.backbone.hidden_size > 0
    assert cfg.model.embedding.hidden_size == cfg.model.backbone.hidden_size


def test_inheritance_extends_tiny():
    # research_16gb extends tiny but overrides sizes.
    tiny = load_config("tiny")
    research = load_config("research_16gb")
    assert research.model.backbone.n_blocks != tiny.model.backbone.n_blocks
    assert research.model.backbone.hidden_size == 384
    assert research.model.backbone.attn_query_chunk_size == 64
    assert research.peft.mode == "routed"
    assert research.peft.ewc_lambda == 0
    assert research.peft.replay_buffer_size == 0
    assert research.model.backbone.attn_window > 0
    assert research.train.activation_checkpointing is True
    assert research.device == "cuda"
    assert research.model.tokenizer.two_stage is False
    assert research.model.backbone.rc_equivariant is False


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        HelixConfig.from_dict({"model": {"backbone": {"not_a_real_key": 1}}})


def test_roundtrip_to_dict():
    cfg = load_config("tiny")
    again = HelixConfig.from_dict(cfg.to_dict())
    assert again.to_dict() == cfg.to_dict()


@pytest.mark.parametrize(
    "override",
    [
        {"model": {"tokenizer": {"two_stage": True}}},
        {"model": {"backbone": {"rc_equivariant": True}}},
    ],
)
def test_unimplemented_architecture_flags_fail_loudly(override):
    with pytest.raises(ValueError):
        load_config("tiny", overrides=override)


@pytest.mark.parametrize(
    "override",
    [
        {"peft": {"mode": "isolated", "router": "learned"}},
        {"peft": {"mode": "routed", "router": "learned", "ewc_lambda": 1.0}},
        {"peft": {"mode": "shared", "orthogonality_lambda": 0.1}},
        {"model": {"backbone": {"attn_query_chunk_size": 0}}},
    ],
)
def test_inert_or_invalid_mode_settings_fail_loudly(override):
    with pytest.raises(ValueError):
        load_config("tiny", overrides=override)


@pytest.mark.parametrize(
    "name", ["peft_isolated", "peft_shared", "peft_shared_plain", "peft_routed"]
)
def test_continual_mode_ablations_validate(name):
    from helix.eval.ablations import make_ablation_config

    cfg = make_ablation_config(load_config("research_16gb"), name)
    assert cfg.peft.mode == name.removeprefix("peft_").removesuffix("_plain")
