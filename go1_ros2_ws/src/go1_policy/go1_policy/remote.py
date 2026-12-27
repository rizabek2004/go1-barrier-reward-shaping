"""The Go1 wireless remote (read through the low-level state) as buttons and policy commands.

Stick mapping (normal mode):            left stick up/down -> vx, left/right -> vy, right stick left/right -> yaw rate
Posture mode (hold L1, walking stops):  right stick up/down -> body pitch (up = nose up), left stick up/down -> height
Commands are scaled by the max_* limits (start low on hardware), dead-banded, rate-limited and clipped to the ranges
the policy was trained on. Signs follow walk-these-ways' deployment (stick right -> negative yaw rate, i.e. turn
right); flip them with the *_sign parameters if your remote differs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BUTTONS = {"R1": 1, "L1": 2, "START": 4, "SELECT": 8, "R2": 16, "L2": 32, "F1": 64, "F2": 128, "A": 256, "B": 512,
           "X": 1024, "Y": 2048, "UP": 4096, "RIGHT": 8192, "DOWN": 16384, "LEFT": 32768}


def mask(*names: str) -> int:
    m = 0
    for n in names:
        m |= BUTTONS[n]
    return m


def pressed(buttons: int) -> list[str]:
    return [n for n, b in BUTTONS.items() if buttons & b]


@dataclass
class RemoteInput:
    buttons: int = 0
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0


class ButtonEdges:
    """Rising edges of the button bits between calls."""

    def __init__(self):
        self._last = 0

    def update(self, buttons: int) -> int:
        rising = buttons & ~self._last
        self._last = buttons
        return rising


@dataclass
class CommandConfig:
    max_vx: float = 0.5          # m/s at full stick (the policy was trained to +-1.0)
    max_vy: float = 0.3          # m/s (trained +-0.6)
    max_wz: float = 0.8          # rad/s (trained +-1.0)
    max_pitch: float = 0.3       # rad in posture mode (trained +-0.4)
    nominal_height: float = 0.30  # m, the training default
    height_span: float = 0.04    # m above / below nominal at full stick in posture mode (trained 0.22-0.34)
    deadband: float = 0.08
    vx_rate: float = 1.0         # command rate limits (per s)
    vy_rate: float = 1.0
    wz_rate: float = 2.0
    pitch_rate: float = 0.5
    height_rate: float = 0.1
    vx_sign: float = 1.0
    vy_sign: float = -1.0        # stick right -> move right (negative y)
    wz_sign: float = -1.0        # stick right -> turn right (negative yaw rate)
    pitch_sign: float = 1.0
    height_sign: float = 1.0
    posture_button: str = "L1"


def _dead(x: float, d: float) -> float:
    if abs(x) <= d:
        return 0.0
    return float(np.sign(x)) * (abs(x) - d) / (1.0 - d)


class CommandMapper:
    """Remote -> [vx, vy, yaw rate, pitch, height], clipped to the trained command ranges."""

    def __init__(self, cfg: CommandConfig, ranges: dict[str, tuple[float, float]]):
        self.cfg = cfg
        self.lo = np.array([ranges["lin_vel_x"][0], ranges["lin_vel_y"][0], ranges["ang_vel_z"][0],
                            ranges["body_pitch"][0], ranges["body_height"][0]])
        self.hi = np.array([ranges["lin_vel_x"][1], ranges["lin_vel_y"][1], ranges["ang_vel_z"][1],
                            ranges["body_pitch"][1], ranges["body_height"][1]])
        self.rate = np.array([cfg.vx_rate, cfg.vy_rate, cfg.wz_rate, cfg.pitch_rate, cfg.height_rate])
        self.reset()

    def reset(self) -> None:
        self.cmd = self.neutral()

    def neutral(self) -> np.ndarray:
        return np.clip(np.array([0.0, 0.0, 0.0, 0.0, self.cfg.nominal_height]), self.lo, self.hi)

    def target(self, r: RemoteInput) -> np.ndarray:
        c, d = self.cfg, self.cfg.deadband
        t = self.neutral()
        if r.buttons & BUTTONS[c.posture_button]:
            t[3] = c.pitch_sign * c.max_pitch * _dead(r.ry, d)
            t[4] = c.nominal_height + c.height_sign * c.height_span * _dead(r.ly, d)
        else:
            t[0] = c.vx_sign * c.max_vx * _dead(r.ly, d)
            t[1] = c.vy_sign * c.max_vy * _dead(r.lx, d)
            t[2] = c.wz_sign * c.max_wz * _dead(r.rx, d)
        return np.clip(t, self.lo, self.hi)

    def step(self, r: RemoteInput, dt: float) -> np.ndarray:
        t = self.target(r)
        self.cmd = self.cmd + np.clip(t - self.cmd, -self.rate * dt, self.rate * dt)
        return self.cmd.copy()
