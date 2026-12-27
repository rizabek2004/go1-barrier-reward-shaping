"""Scalar command terms for body pitch and base height (walk-these-ways style)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class UniformScalarCommand(CommandTerm):
    """A single scalar command sampled uniformly from ``cfg.range`` at every resample."""

    cfg: UniformScalarCommandCfg

    def __init__(self, cfg: UniformScalarCommandCfg, env):
        super().__init__(cfg, env)
        self._command = torch.full((self.num_envs, 1), cfg.default, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        lo, hi = self.cfg.range
        cmd = torch.empty(len(env_ids), device=self.device).uniform_(lo, hi)
        # a fraction of envs hold the default value, so the policy also learns the nominal posture
        hold = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_default_envs
        cmd[hold] = self.cfg.default
        self._command[env_ids, 0] = cmd

    def _update_command(self):
        pass


@configclass
class UniformScalarCommandCfg(CommandTermCfg):
    class_type: type = UniformScalarCommand
    range: tuple[float, float] = MISSING
    default: float = 0.0
    rel_default_envs: float = 0.2
