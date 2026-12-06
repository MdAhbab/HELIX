"""Staged training curriculum.

Sequences the run through stages that grow the context length and switch on the
contrastive/domain terms only after the tokenizer and motif module have stabilised.
Also anneals the gradient-reversal strength upward to avoid early representational
collapse. When no stages are configured, the whole run is a single default stage.
"""

from __future__ import annotations

from dataclasses import dataclass

from helix.config.schema import CurriculumStage, LossConfig


@dataclass
class ActiveStage:
    index: int
    stage: CurriculumStage
    local_step: int


class Curriculum:
    def __init__(
        self,
        stages: list[CurriculumStage],
        loss_config: LossConfig,
        default_max_length: int,
        max_steps: int,
    ):
        self.loss_config = loss_config
        if stages:
            self.stages = stages
        else:
            self.stages = [
                CurriculumStage(name="default", max_length=default_max_length, steps=max_steps)
            ]
        self._boundaries: list[int] = []
        acc = 0
        for s in self.stages:
            acc += s.steps
            self._boundaries.append(acc)
        self.total_steps = acc

    def active(self, step: int) -> ActiveStage:
        """Return the stage owning global ``step`` (clamped to the last stage)."""
        prev = 0
        for i, boundary in enumerate(self._boundaries):
            if step < boundary:
                return ActiveStage(i, self.stages[i], step - prev)
            prev = boundary
        last = len(self.stages) - 1
        prev_boundary = self._boundaries[-2] if len(self._boundaries) > 1 else 0
        return ActiveStage(last, self.stages[last], step - prev_boundary)

    def max_length(self, step: int) -> int:
        return self.active(step).stage.max_length

    def loss_scales(self, step: int) -> dict[str, float]:
        return dict(self.active(step).stage.loss_scales)

    def grl_lambda(self, step: int) -> float:
        """Annealed gradient-reversal strength for global ``step``.

        Linear warmup to ``grl_lambda_max`` over ``grl_warmup_steps``, scaled by the
        active stage's ``grl_scale`` (0 disables reversal during stabilisation).
        """
        cfg = self.loss_config
        warm = 1.0
        if cfg.grl_warmup_steps > 0:
            warm = min(1.0, step / cfg.grl_warmup_steps)
        return cfg.grl_lambda_max * warm * self.active(step).stage.grl_scale
