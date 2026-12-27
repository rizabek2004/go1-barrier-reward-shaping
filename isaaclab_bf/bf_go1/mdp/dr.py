"""Domain-randomization pieces that Isaac Lab does not ship, mirroring walk-these-ways (scripts/train.py).

- motor strength:   per-env, per-joint torque scale on the actuator-net output (wtw: torques * motor_strengths)
- motor offset:     per-env, per-joint joint-calibration error (wtw: joint_pos_err = q - target + motor_offsets)
- action lag:       per-env lag of k ~ U{lo..hi} physics steps on joint targets, resampled at reset
                    (wtw uses a fixed 6 steps = 30 ms; batches 1-9 train without it, rollout.py --lag_max applies
                    it at test time; the sim-to-real batch 10 trains with wtw's 6 steps)
- gravity:          per-env gravity offset applied as m_i * dg on every body, world frame
                    (wtw changes the global sim gravity; here each env gets its own sample)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.actuators import ActuatorNetMLP
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass


class StrengthActuatorNetMLP(ActuatorNetMLP):
    """Go1 actuator net whose torque is scaled per env and joint before effort clipping."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor_strength = torch.ones(self._num_envs, self.num_joints, device=self._device)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        return super()._clip_effort(effort * self.motor_strength)


class RandomizedJointPositionAction(JointPositionAction):
    """Joint position action with a motor calibration offset and a per-env physics-step lag on the targets.

    It also integrates the mechanical energy sum_j |tau_j * qdot_j| dt at physics rate, for the energy metric.
    """

    cfg: RandomizedJointPositionActionCfg

    def __init__(self, cfg: RandomizedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        n = len(self._joint_ids) if not isinstance(self._joint_ids, slice) else self._asset.num_joints
        self.motor_offset = torch.zeros(self.num_envs, n, device=self.device)
        default = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        lo, hi = cfg.lag_physics_steps_range
        self._max_lag = hi
        # ring of the last hi+1 targets, newest at index hi; env i reads index hi - lag_steps[i]
        self._lag = default.unsqueeze(0).repeat(hi + 1, 1, 1)
        self.lag_steps = torch.randint(lo, hi + 1, (self.num_envs,), device=self.device)
        self._env_idx = torch.arange(self.num_envs, device=self.device)
        self._physics_dt = env.physics_dt
        self.energy = torch.zeros(self.num_envs, device=self.device)
        self.last_episode_energy = torch.zeros(self.num_envs, device=self.device)

    def apply_actions(self):
        # energy of the physics step that just finished (torques are the ones applied in it)
        tau = self._asset.data.applied_torque[:, self._joint_ids]
        qd = self._asset.data.joint_vel[:, self._joint_ids]
        self.energy += torch.sum(torch.abs(tau * qd), dim=1) * self._physics_dt

        target = self.processed_actions
        if self._max_lag > 0:
            self._lag = torch.roll(self._lag, -1, dims=0)
            self._lag[-1] = target
            target = self._lag[self._max_lag - self.lag_steps, self._env_idx]
        self._asset.set_joint_position_target(target - self.motor_offset, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        default = self._asset.data.default_joint_pos[env_ids][:, self._joint_ids]
        self._lag[:, env_ids] = default
        lag_lo, lag_hi = self.cfg.lag_physics_steps_range
        n = self.lag_steps[env_ids].numel()
        self.lag_steps[env_ids] = torch.randint(lag_lo, lag_hi + 1, (n,), device=self.device)
        lo, hi = self.cfg.motor_offset_range
        self.motor_offset[env_ids] = torch.empty_like(self.motor_offset[env_ids]).uniform_(lo, hi)
        self.last_episode_energy[env_ids] = self.energy[env_ids]
        self.energy[env_ids] = 0.0


@configclass
class RandomizedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = RandomizedJointPositionAction
    lag_physics_steps_range: tuple[int, int] = (0, 0)
    motor_offset_range: tuple[float, float] = (-0.02, 0.02)


def randomize_motor_strength(env, env_ids, strength_range: tuple[float, float], asset_cfg: SceneEntityCfg, actuator_name: str):
    asset: Articulation = env.scene[asset_cfg.name]
    act = asset.actuators[actuator_name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = strength_range
    act.motor_strength[env_ids] = torch.empty(len(env_ids), act.num_joints, device=env.device).uniform_(lo, hi)


def randomize_motor_offset(env, env_ids, offset_range: tuple[float, float], action_name: str = "joint_pos"):
    """Resample the joint-calibration offset of a RandomizedJointPositionAction (wtw re-draws it with the motor
    strengths every rand_interval_s = 4 s of an episode, not only at reset)."""
    term = env.action_manager.get_term(action_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = offset_range
    term.motor_offset[env_ids] = torch.empty(len(env_ids), term.motor_offset.shape[1], device=env.device).uniform_(lo, hi)


def randomize_gravity_offset(env, env_ids, offset_range: tuple[float, float], asset_cfg: SceneEntityCfg):
    """Per-env gravity perturbation dg ~ U(offset_range)^3 m/s^2, applied as a world-frame force m_i * dg."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = offset_range
    dg = torch.empty(len(env_ids), 1, 3, device=env.device).uniform_(lo, hi)
    masses = asset.root_physx_view.get_masses().to(env.device)[env_ids]  # (n, bodies); includes added base mass
    forces = masses.unsqueeze(-1) * dg
    torques = torch.zeros_like(forces)
    asset.set_external_force_and_torque(forces, torques, env_ids=env_ids, is_global=True)
    if not hasattr(env, "_bf_gravity_offset"):
        env._bf_gravity_offset = torch.zeros(env.num_envs, 3, device=env.device)
    env._bf_gravity_offset[env_ids] = dg[:, 0]
