"""Rebuild the training observation (Isaac Lab ObservationManager, group "policy") from what the robot reports.

Per term (deploy_config.yaml observation.terms, in that order), one frame of:
  base_ang_vel       IMU gyroscope, base frame (Isaac Lab root_ang_vel_b)
  projected_gravity  gravity direction in the base frame, R(q)^T [0, 0, -1] from the IMU quaternion (w, x, y, z)
  velocity_commands  vx, vy (m/s, base frame), yaw rate (rad/s)
  pitch_command      rad, positive = nose up
  height_command     m
  joint_pos          q - default_q, Isaac Lab joint order
  joint_vel          dq, Isaac Lab joint order
  actions            the previous raw action (after the +-clip)
  clock              gait clock, FL FR RL RR
Each term keeps its own history of `history` frames, oldest first, and the terms are concatenated (Isaac Lab
CircularBuffer + flatten_history_dim). After a reset the first frame fills the whole history, as Isaac Lab's buffer does
on its first push. No scaling, no clipping, no noise (the noise is a training-time corruption only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .deploy import PolicySpec


@dataclass
class RawFrame:
    q_sdk: np.ndarray          # (12,) rad, SDK order
    dq_sdk: np.ndarray         # (12,) rad/s, SDK order
    quat_wxyz: np.ndarray      # (4,)
    gyro: np.ndarray           # (3,) rad/s, base frame
    commands: np.ndarray       # (5,) vx, vy, yaw rate, pitch, height
    last_action: np.ndarray    # (12,) Isaac Lab order, clipped
    clock: np.ndarray          # (4,)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """R(q)^T [0, 0, -1] for a unit quaternion (w, x, y, z) (Isaac Lab quat_apply_inverse)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    # third row of R, negated: R^T e_z = (R_zx, R_zy, R_zz)
    return -np.array([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)])


class ObservationBuilder:
    def __init__(self, spec: PolicySpec):
        self.spec = spec
        self._hist: dict[str, deque] = {t.name: deque(maxlen=spec.history) for t in spec.terms}
        known = {"base_ang_vel", "projected_gravity", "velocity_commands", "pitch_command", "height_command",
                 "joint_pos", "joint_vel", "actions", "clock"}
        unknown = [t.name for t in spec.terms if t.name not in known]
        if unknown:
            raise ValueError(f"observation terms this builder does not know: {unknown}")

    def frame_terms(self, f: RawFrame) -> dict[str, np.ndarray]:
        s = self.spec
        q = s.to_isaaclab(np.asarray(f.q_sdk, dtype=np.float64))
        dq = s.to_isaaclab(np.asarray(f.dq_sdk, dtype=np.float64))
        c = np.asarray(f.commands, dtype=np.float64)
        vals = {
            "base_ang_vel": np.asarray(f.gyro, dtype=np.float64),
            "projected_gravity": projected_gravity(f.quat_wxyz),
            "velocity_commands": c[:3],
            "pitch_command": c[3:4],
            "height_command": c[4:5],
            "joint_pos": q - s.default_q,
            "joint_vel": dq,
            "actions": np.asarray(f.last_action, dtype=np.float64),
            "clock": np.asarray(f.clock, dtype=np.float64),
        }
        for t in s.terms:
            if vals[t.name].shape != (t.per_frame,):
                raise ValueError(f"term {t.name}: shape {vals[t.name].shape}, expected ({t.per_frame},)")
        return vals

    def reset(self) -> None:
        for h in self._hist.values():
            h.clear()

    def push(self, f: RawFrame) -> np.ndarray:
        """Append one frame (the first after a reset fills the history) and return the policy input (float32)."""
        vals = self.frame_terms(f)
        for t in self.spec.terms:
            h = self._hist[t.name]
            if not h:
                h.extend([vals[t.name]] * self.spec.history)
            else:
                h.append(vals[t.name])
        return np.concatenate([np.concatenate(list(self._hist[t.name])) for t in self.spec.terms]).astype(np.float32)
