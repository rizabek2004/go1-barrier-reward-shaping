"""walk-these-ways' gait clock as the training env runs it (isaaclab_bf/bf_go1/mdp/gait.py): an index advancing by
frequency * dt each control step, from 0 at reset; foot i's phase is (index + offset_i) mod 1, warped so that stance
fills the first half of the observed cycle; the policy sees sin(2 pi warped) per foot (FL, FR, RL, RR).

Timing as in training: the observation at reset uses index 0, and every step advances the clock before the next
observation is built (bf_go1/mult_env.py advances it in the reward computation, which precedes the observation)."""

from __future__ import annotations

import math

import numpy as np


class GaitClock:
    def __init__(self, frequency: float, duration: float, offsets):
        self.frequency = float(frequency)
        self.duration = float(duration)
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.index = 0.0

    def reset(self) -> None:
        self.index = 0.0

    def step(self, dt: float) -> None:
        self.index = math.fmod(self.index + dt * self.frequency, 1.0)

    def clock(self) -> np.ndarray:
        x = np.mod(self.index + self.offsets, 1.0)
        d = self.duration
        warped = np.where(x < d, x * (0.5 / d), 0.5 + (x - d) * (0.5 / (1.0 - d)))
        return np.sin(2.0 * math.pi * warped)
