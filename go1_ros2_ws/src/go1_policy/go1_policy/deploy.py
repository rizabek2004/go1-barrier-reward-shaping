"""A deployable policy: deploy_config.yaml (written by isaaclab_bf/rollout.py --mode export) plus weights.npz
(tools/export_policies.py). Everything the robot side needs to rebuild the training observation and to turn an action
into joint targets comes from these two files; nothing is hard-coded here."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import yaml

from .mlp import NumpyMLP


@dataclass
class ObsTerm:
    name: str
    per_frame: int


@dataclass
class PolicySpec:
    name: str
    input_dim: int
    output_dim: int
    control_hz: float
    joint_names: list[str]                 # Isaac Lab order (the policy's order)
    sdk_order: list[str]
    isaaclab_to_sdk: np.ndarray            # q_sdk = q_isaaclab[isaaclab_to_sdk]
    sdk_to_isaaclab: np.ndarray            # q_isaaclab = q_sdk[sdk_to_isaaclab]
    default_q: np.ndarray                  # Isaac Lab order
    action_scale: float
    action_clip: float
    kp: float
    kd: float
    history: int
    terms: list[ObsTerm]
    gait_frequency: float
    gait_duration: float
    gait_offsets: np.ndarray               # FL, FR, RL, RR
    command_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    latency: str = ""

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def default_q_sdk(self) -> np.ndarray:
        return self.default_q[self.isaaclab_to_sdk]

    def to_isaaclab(self, x_sdk: np.ndarray) -> np.ndarray:
        return np.asarray(x_sdk)[..., self.sdk_to_isaaclab]

    def to_sdk(self, x_isaaclab: np.ndarray) -> np.ndarray:
        return np.asarray(x_isaaclab)[..., self.isaaclab_to_sdk]

    def joint_targets(self, action: np.ndarray) -> np.ndarray:
        """Isaac Lab-order joint position targets for a raw policy action (the training action term)."""
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_clip, self.action_clip)
        return self.default_q + self.action_scale * a


def load_spec(path: str, name: str | None = None) -> PolicySpec:
    c = yaml.safe_load(open(path))
    obs = c["observation"]
    terms = [ObsTerm(t["term"], int(t["per_frame"])) for t in obs["terms"]]
    gait = c.get("gait_clock")
    if gait is None:
        raise ValueError(f"{path}: no gait_clock section (the policy needs walk-these-ways' clock inputs)")
    spec = PolicySpec(
        name=name or os.path.basename(os.path.dirname(os.path.abspath(path))),
        input_dim=int(c["policy_input_dim"]),
        output_dim=int(c["policy_output_dim"]),
        control_hz=float(c["control_hz"]),
        joint_names=list(c["joint_names_isaaclab_order"]),
        sdk_order=list(c["sdk_order"]),
        isaaclab_to_sdk=np.asarray(c["isaaclab_to_sdk"], dtype=np.int64),
        sdk_to_isaaclab=np.asarray(c["sdk_to_isaaclab"], dtype=np.int64),
        default_q=np.asarray(c["default_joint_pos_isaaclab_order"], dtype=np.float64),
        action_scale=float(c["action"]["action_scale"]),
        action_clip=float(c["action"]["clip"]),
        kp=float(c["pd_gains_hardware"]["kp"]),
        kd=float(c["pd_gains_hardware"]["kd"]),
        history=int(obs["history_length"]),
        terms=terms,
        gait_frequency=float(gait["frequency_hz"]),
        gait_duration=float(gait["duration"]),
        gait_offsets=np.asarray(gait["offsets_FL_FR_RL_RR"], dtype=np.float64),
        command_ranges={k: (float(v[0]), float(v[1])) for k, v in c["command_ranges"].items()},
        latency=str(c.get("latency", "")),
    )
    validate(spec)
    return spec


def validate(spec: PolicySpec) -> None:
    n = len(spec.joint_names)
    if n != 12 or spec.output_dim != 12:
        raise ValueError("expected 12 joints / 12 actions")
    if sorted(spec.joint_names) != sorted(spec.sdk_order):
        raise ValueError("joint_names and sdk_order name different joints")
    for i, name in enumerate(spec.sdk_order):  # the index maps must agree with the names
        if spec.joint_names[spec.isaaclab_to_sdk[i]] != name:
            raise ValueError("isaaclab_to_sdk does not match the joint names")
    for i, name in enumerate(spec.joint_names):
        if spec.sdk_order[spec.sdk_to_isaaclab[i]] != name:
            raise ValueError("sdk_to_isaaclab does not match the joint names")
    if sum(t.per_frame for t in spec.terms) * spec.history != spec.input_dim:
        raise ValueError("observation layout does not add up to policy_input_dim")


def load_policy(policy_dir: str) -> tuple[PolicySpec, NumpyMLP]:
    spec = load_spec(os.path.join(policy_dir, "deploy_config.yaml"))
    mlp = NumpyMLP.from_npz(os.path.join(policy_dir, "weights.npz"))
    if mlp.input_dim != spec.input_dim or mlp.output_dim != spec.output_dim:
        raise ValueError(f"{policy_dir}: weights {mlp.input_dim}->{mlp.output_dim} vs config {spec.input_dim}->{spec.output_dim}")
    return spec, mlp
