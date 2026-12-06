"""Re-warmed warmup-stable-decay schedule for continued pre-training (phase 2 of the G4 run)."""
import math

import pytest
import torch

from helix.config.loader import _validate_config
from helix.config.schema import CurriculumStage, HelixConfig, SchedulerConfig
from helix.train.optim import build_scheduler

BASE_LR = 6e-4


def _sched(cfg: SchedulerConfig, total: int):
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=BASE_LR)
    return opt, build_scheduler(opt, cfg, total)


def _mult(sched, step: int) -> float:
    return sched.lr_lambdas[0](step)


def _wsd(**kw) -> SchedulerConfig:
    base = {"name": "wsd", "warmup_steps": 1000, "min_lr_ratio": 0.1, "restart_step": 40_000,
            "base_total_steps": 41_000, "rewarm_steps": 1000, "peak_ratio": 0.5, "decay_steps": 5000}
    base.update(kw)
    return SchedulerConfig(**base)


def test_wsd_keeps_the_original_cosine_before_the_restart():
    _, cos = _sched(SchedulerConfig(name="cosine", warmup_steps=1000, min_lr_ratio=0.1), 41_000)
    _, wsd = _sched(_wsd(), 73_000)
    for step in (0, 500, 999, 1000, 20_000, 39_999):
        assert math.isclose(_mult(cos, step), _mult(wsd, step), rel_tol=1e-12)


def test_wsd_rewarm_stable_decay_shape():
    _, s = _sched(_wsd(), 73_000)
    assert math.isclose(_mult(s, 40_000), 0.1 + 0.4 / 1000)        # first re-warm step, just above the floor
    assert math.isclose(_mult(s, 40_999), 0.5)                     # re-warm reaches the peak
    assert _mult(s, 41_000) == _mult(s, 67_999) == 0.5             # stable
    assert _mult(s, 68_000) < 0.5                                  # decay starts at total - decay_steps
    assert math.isclose(_mult(s, 72_999), 0.1)                     # last step at the floor
    vals = [_mult(s, k) for k in range(68_000, 73_000)]
    assert all(a >= b for a, b in zip(vals, vals[1:], strict=False))             # monotone decay


def test_wsd_resume_from_a_cosine_checkpoint_gives_the_new_schedule():
    """The trainer restores LambdaLR state (base_lrs, last_epoch) and keeps the new lambda."""
    opt, cos = _sched(SchedulerConfig(name="cosine", warmup_steps=1000, min_lr_ratio=0.1), 41_000)
    for _ in range(40_000):
        opt.step()
        cos.step()
    state = cos.state_dict()
    assert math.isclose(cos.get_last_lr()[0], BASE_LR * _mult(cos, 40_000))
    opt2, wsd = _sched(_wsd(), 73_000)
    wsd.load_state_dict(state)
    opt2.step()
    wsd.step()                                                    # -> step 40,001
    assert math.isclose(wsd.get_last_lr()[0], BASE_LR * (0.1 + 0.4 * 2 / 1000))


def _cfg(**sched) -> HelixConfig:
    cfg = HelixConfig()
    cfg.curriculum = [CurriculumStage(name="a", max_length=64, steps=40_000),
                      CurriculumStage(name="b", max_length=64, steps=33_000)]
    cfg.train.max_steps = 73_000
    cfg.train.scheduler = _wsd(**sched)
    return cfg


def test_wsd_validation():
    _validate_config(_cfg())
    with pytest.raises(ValueError, match="decay start"):
        _validate_config(_cfg(decay_steps=33_000))
    with pytest.raises(ValueError, match="peak_ratio"):
        _validate_config(_cfg(peak_ratio=1.5))
    bad = _cfg()
    bad.train.scheduler.name = "cosin"
    with pytest.raises(ValueError, match="scheduler.name"):
        _validate_config(bad)
