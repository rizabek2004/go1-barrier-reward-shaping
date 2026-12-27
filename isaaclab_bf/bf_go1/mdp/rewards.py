"""Reward terms: pitch / height tracking and the barrier shaping terms (paper eqs. 5-9)."""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, quat_apply_yaw, quat_conjugate, quat_from_euler_xyz

from .barrier_math import exp_barrier, exp_barrier_parts, quad_barrier_parts


def desired_projected_gravity(env, command_name: str = "body_pitch") -> torch.Tensor:
    """Gravity direction in the base frame for a base pitched by the commanded angle (zero roll).

    Same construction as walk-these-ways ``_reward_orientation_control``.
    """
    pitch = env.command_manager.get_command(command_name)[:, 0]
    zeros = torch.zeros_like(pitch)
    # rotate by -pitch about y, as walk-these-ways does: a positive command means nose up
    quat = quat_from_euler_xyz(zeros, -pitch, zeros)
    gravity = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    return quat_apply_inverse(quat, gravity)


def pitch_error_sq(env, command_name: str = "body_pitch", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    g_des = desired_projected_gravity(env, command_name)
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2] - g_des[:, :2]), dim=1)


def track_pitch_exp(env, std: float, command_name: str = "body_pitch", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Angle-tracking reward: exp(-||g_xy - g_des_xy||^2 / std^2)."""
    return torch.exp(-pitch_error_sq(env, command_name, asset_cfg) / std**2)


def height_error_sq(env, command_name: str = "body_height", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Squared error of base height vs. the commanded height (walk-these-ways ``_reward_jump``, flat ground)."""
    asset: Articulation = env.scene[asset_cfg.name]
    target = env.command_manager.get_command(command_name)[:, 0]
    return torch.square(asset.data.root_pos_w[:, 2] - target)


def track_height_exp(env, std: float, command_name: str = "body_height", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    return torch.exp(-height_error_sq(env, command_name, asset_cfg) / std**2)


class barrier_exp(ManagerTermBase):
    """Exponential barrier reward on joint angles, with h_dot from a finite difference (paper eq. 4 note).
    Used by batches 2 and 3; batch 4 uses barrier_exp_qdot / barrier_quad_qdot below.

    Bounds are the articulation's physical joint limits. On the first step of an episode there is no
    previous sample, so h_dot is taken as zero there.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset: Articulation = env.scene[asset_cfg.name]
        limits = self._asset.data.joint_pos_limits
        self._q_min = limits[..., 0].clone()
        self._q_max = limits[..., 1].clone()
        self._q_prev = self._asset.data.joint_pos.clone()

    def __call__(self, env, A: float, B: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        q = self._asset.data.joint_pos
        q_dot = (q - self._q_prev) / env.step_dt
        # first step after a reset: the stored sample belongs to the previous episode
        q_dot[env.episode_length_buf <= 1] = 0.0
        self._q_prev = q.clone()
        return exp_barrier(q, q_dot, self._q_min, self._q_max, A, B)


def _joint_state(env, asset_cfg: SceneEntityCfg):
    asset: Articulation = env.scene[asset_cfg.name]
    limits = asset.data.joint_pos_limits
    return asset.data.joint_pos, asset.data.joint_vel, limits[..., 0], limits[..., 1]


def barrier_exp_qdot(env, A: float, B: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """r_BF with h_exp (eq. 8) and the analytic h_dot = h'(q) q_dot (eq. 9), q_dot being the measured joint velocities
    (the same values as the joint_vel observation, which is noise-free in batch 4). Bounds: physical joint limits.
    The two summands are left in env._bf_barrier_parts for MetricsWrapper."""
    q, q_dot, q_min, q_max = _joint_state(env, asset_cfg)
    env._bf_barrier_parts = exp_barrier_parts(q, q_dot, q_min, q_max, A, B)
    return env._bf_barrier_parts[0] + env._bf_barrier_parts[1]


def barrier_quad_qdot(env, A: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """r_BF with h_quad (eq. 7) and the analytic h_dot = h'(q) q_dot (eq. 9). Bounds: physical joint limits."""
    q, q_dot, q_min, q_max = _joint_state(env, asset_cfg)
    env._bf_barrier_parts = quad_barrier_parts(q, q_dot, q_min, q_max, A)
    return env._bf_barrier_parts[0] + env._bf_barrier_parts[1]


def orientation_control(env, command_name: str = "body_pitch", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """walk-these-ways _reward_orientation_control: ||g_xy - g_des_xy||^2 for the commanded pitch (use a negative
    weight; wtw's Go1 scale is -5)."""
    return pitch_error_sq(env, command_name, asset_cfg)


def jump(env, command_name: str = "body_height", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """walk-these-ways _reward_jump: -(z - z_cmd)^2 (use a positive weight; wtw's Go1 scale is 10)."""
    return -height_error_sq(env, command_name, asset_cfg)


class barrier_exp_fd(ManagerTermBase):
    """r_BF = h_dot + gamma h with h_exp (eq. 8) and the paper's finite difference h_dot ~ h'(s_t) (s_t - s_{t-1}) / dt
    (sec. III), summed over the 12 joints (batch 6).

    quantity="pos": s = joint angles, bounds = the articulation's joint position limits.
    quantity="vel": s = joint angular velocities, bounds = +- the articulation's joint velocity limits.
    s_{t-1} is the previous step's sample, or on an episode's first step its initial state: reset() runs after the reset
    events have written it (ManagerBasedRLEnv._reset_idx). The two summands (gamma h, h_dot) are left in
    env._bf_parts[quantity] for MetricsWrapper.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._quantity = cfg.params.get("quantity", "pos")
        if self._quantity == "pos":
            limits = self._asset.data.joint_pos_limits
            self._lo, self._hi = limits[..., 0].clone(), limits[..., 1].clone()
        elif self._quantity == "vel":
            vmax = self._asset.data.joint_vel_limits.clone()
            self._lo, self._hi = -vmax, vmax
        else:
            raise ValueError(f"quantity must be 'pos' or 'vel', not {self._quantity}")
        self._prev = self._value().clone()

    def _value(self):
        return self._asset.data.joint_pos if self._quantity == "pos" else self._asset.data.joint_vel

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev[env_ids] = self._value()[env_ids]

    def __call__(self, env, A: float, B: float, quantity: str = "pos", gamma: float = 1.0,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        s = self._value()
        s_dot = (s - self._prev) / env.step_dt
        self._prev = s.clone()
        h, h_dot = exp_barrier_parts(s, s_dot, self._lo, self._hi, A, B)
        if not hasattr(env, "_bf_parts"):
            env._bf_parts = {}
        env._bf_parts[self._quantity] = (gamma * h, h_dot)
        return h_dot + gamma * h


class barrier_exp_anymal(ManagerTermBase):
    """r_bf of barrier_shaping/env/anymal.py: sum_j [h(pos_j) + vel_scale * h'(pos_j) * qdot_j] (batch 5,
    ANYMAL_BF_TO_ISAACLAB_GO1.md step 3; same code plus the logging hook below).

    Bounds are offsets from the default joint pose. bounds=None -> the articulation's physical joint limits;
    otherwise {joint-name regex: (lo, hi)} covering every joint. The two summands (h, vel_scale * h' q_dot) are left in
    env._bf_barrier_parts and vel_scale in env._bf_hdot_scale for MetricsWrapper.
    """

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        default = self.asset.data.default_joint_pos[0]
        bounds = cfg.params.get("bounds")
        if bounds is None:
            limits = self.asset.data.joint_pos_limits[0]
            self.lo, self.hi = limits[:, 0] - default, limits[:, 1] - default
        else:
            self.lo = torch.full_like(default, float("nan"))
            self.hi = self.lo.clone()
            for expr, (lo, hi) in bounds.items():
                ids, _ = self.asset.find_joints(expr)
                self.lo[ids], self.hi[ids] = lo, hi
            assert not torch.isnan(self.lo).any(), "every joint needs a bound"
        assert torch.all((self.lo < 0) & (self.hi > 0)), "default pose must lie inside the bounds"

    def __call__(self, env, A: float, B: float, vel_scale: float,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), bounds: dict | None = None) -> torch.Tensor:
        pos = self.asset.data.joint_pos - self.asset.data.default_joint_pos
        vel = self.asset.data.joint_vel * vel_scale
        e_hi = torch.exp(B * (pos - self.hi))
        e_lo = torch.exp(B * (self.lo - pos))
        h = torch.sum(A * (1.0 - e_hi - e_lo), dim=1)
        h_dot = torch.sum(A * B * vel * (e_lo - e_hi), dim=1)
        env._bf_barrier_parts = (h, h_dot)
        env._bf_hdot_scale = vel_scale
        return h + h_dot


# --- walk-these-ways' gait terms (go1_gym/envs/rewards/corl_rewards.py), batch 8 ---------------------------------------
# They use the gait clock env.gait (bf_go1/mdp/gait.py); feet in walk-these-ways' order [FL, FR, RL, RR] (resolve the
# SceneEntityCfg with body_names=FEET, preserve_order=True).


def clock_inputs(env):
    """Observation: sin(2 pi phase) per foot (walk-these-ways observe_clock_inputs)."""
    return env.gait.clock


def tracking_contacts_shaped_force(env, sigma: float, sensor_cfg: SceneEntityCfg):
    """-(1/4) sum_feet (1 - desired_contact) (1 - exp(-|F|^2 / sigma)): force on a foot that should swing."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
    return torch.sum(-(1.0 - env.gait.desired_contact) * (1.0 - torch.exp(-force**2 / sigma)), dim=1) / 4


def tracking_contacts_shaped_vel(env, sigma: float, asset_cfg: SceneEntityCfg):
    """-(1/4) sum_feet desired_contact (1 - exp(-|v|^2 / sigma)): speed of a foot that should stand."""
    speed = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :].norm(dim=-1)
    return torch.sum(-env.gait.desired_contact * (1.0 - torch.exp(-speed**2 / sigma)), dim=1) / 4


def feet_clearance_cmd_linear(env, swing_height: float, asset_cfg: SceneEntityCfg):
    """sum_feet (target - z)^2 (1 - desired_contact), target = swing_height * triangle(swing phase) + 0.02 (foot radius)."""
    phases = 1 - torch.abs(1.0 - torch.clip(env.gait.foot_indices * 2.0 - 1.0, 0.0, 1.0) * 2.0)
    foot_z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    target = swing_height * phases + 0.02
    return torch.sum(torch.square(target - foot_z) * (1.0 - env.gait.desired_contact), dim=1)


def raibert_heuristic(env, stance_width: float, stance_length: float, command_name: str, asset_cfg: SceneEntityCfg):
    """sum (desired - actual)^2 of the feet's xy in the yaw frame; desired = nominal stance + Raibert offset
    (phase * commanded velocity * half a gait period). Nominal [FL, FR, RL, RR] = (+-l/2, +-w/2)."""
    asset: Articulation = env.scene[asset_cfg.name]
    rel = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w.unsqueeze(1)
    q = quat_conjugate(asset.data.root_quat_w).unsqueeze(1).expand(-1, rel.shape[1], -1)
    body = quat_apply_yaw(q.reshape(-1, 4), rel.reshape(-1, 3)).view_as(rel)
    w, ln = stance_width, stance_length
    ys_nom = torch.tensor([w / 2, -w / 2, w / 2, -w / 2], device=env.device).unsqueeze(0)
    xs_nom = torch.tensor([ln / 2, ln / 2, -ln / 2, -ln / 2], device=env.device).unsqueeze(0)
    phases = torch.abs(1.0 - env.gait.foot_indices * 2.0) * 1.0 - 0.5
    cmd = env.command_manager.get_command(command_name)
    half_period = 0.5 / env.gait.frequency
    ys_off = phases * (cmd[:, 2:3] * ln / 2) * half_period
    ys_off[:, 2:4] *= -1
    xs_off = phases * cmd[:, 0:1] * half_period
    desired = torch.stack((xs_nom + xs_off, ys_nom + ys_off), dim=2)
    return torch.sum(torch.square(torch.abs(desired - body[:, :, 0:2])), dim=(1, 2))


class feet_slip(ManagerTermBase):
    """sum_feet contact * |v_xy|^2, contact = vertical force > 1 N now or on the previous step."""

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        self._last = torch.zeros(env.num_envs, len(cfg.params["sensor_cfg"].body_names), dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self._last[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
        contact = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
        filt = contact | self._last
        self._last = contact
        v = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
        return torch.sum(filt * v**2, dim=1)


def collision(env, sensor_cfg: SceneEntityCfg):
    """Number of the given bodies (thighs, calves) touching anything (|F| > 0.1 N)."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
    return torch.sum((force > 0.1).float(), dim=1)
