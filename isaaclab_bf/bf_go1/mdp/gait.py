"""walk-these-ways' gait clock (go1_gym/envs/base/legged_robot.py, _step_contact_targets) for a fixed gait (batch 8).

A per-env gait index advances by frequency * dt each control step (walk-these-ways advances it in post_physics_step,
before the rewards). Foot i's phase is the index plus its offset; with walk-these-ways' parameters (phase, offset,
bound) the feet [FL, FR, RL, RR] get offsets [phase + offset + bound, offset, bound, phase] (pacing_offset = False), so
the trot of its play script (phase 0.5, offset 0, bound 0) moves FL with RR and FR with RL. A foot is in stance for the
first `duration` of its cycle. The policy observes sin(2 pi phase) per foot (observe_clock_inputs); the rewards use the
desired contact state, a normal-CDF-smoothed stance indicator (kappa_gait_probs).
"""

from __future__ import annotations

import math

import torch

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]  # walk-these-ways' foot order


class GaitClock:
    def __init__(self, num_envs: int, device, frequency: float, phase: float, offset: float, bound: float,
                 duration: float, kappa: float):
        self.frequency, self.duration, self.kappa = frequency, duration, kappa
        self.offsets = torch.tensor([phase + offset + bound, offset, bound, phase], device=device)
        self.gait_index = torch.zeros(num_envs, device=device)
        self.foot_indices = torch.zeros(num_envs, 4, device=device)  # unwarped phases in [0, 1), for the clearance term
        self.clock = torch.zeros(num_envs, 4, device=device)
        self.desired_contact = torch.zeros(num_envs, 4, device=device)
        self._cdf = torch.distributions.normal.Normal(0.0, kappa).cdf
        self._update()

    def _update(self):
        idx = self.gait_index.unsqueeze(1) + self.offsets  # (n, 4), walk-these-ways' foot_indices before the warp
        self.foot_indices = torch.remainder(idx, 1.0)
        x = torch.remainder(idx, 1.0)
        d = self.duration
        warped = torch.where(x < d, x * (0.5 / d), 0.5 + (x - d) * (0.5 / (1.0 - d)))
        self.clock = torch.sin(2.0 * math.pi * warped)
        w = torch.remainder(warped, 1.0)
        c = self._cdf
        self.desired_contact = c(w) * (1 - c(w - 0.5)) + c(w - 1) * (1 - c(w - 0.5 - 1))

    def step(self, dt: float):
        self.gait_index = torch.remainder(self.gait_index + dt * self.frequency, 1.0)
        self._update()

    def reset(self, env_ids):
        self.gait_index[env_ids] = 0.0
        self._update()
