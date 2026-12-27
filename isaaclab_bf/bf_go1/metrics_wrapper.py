"""Per-episode metrics for the Fig. 8 panels, written to extras["log"] so rsl_rl puts them in TensorBoard.

Logged under ``BF/<name>`` (rsl_rl writes keys that contain "/" verbatim), averaged over the episodes that end in a step:
  vel_err_sq      mean_t ||v_cmd_xy - v_xy||^2                     (velocity tracking error)
  yaw_err_sq      mean_t (w_cmd_z - w_z)^2
  pitch_reward    mean_t exp(-||g_xy - g_des_xy||^2 / std^2)      (angle tracking reward, unweighted)
  pitch_err_sq    mean_t ||g_xy - g_des_xy||^2
  height_err_sq   mean_t (z - z_cmd)^2                            (jump height error)
  energy          sum over the episode of sum_j |tau_j qdot_j| dt  (eq. 13, physics-rate integration)
  power           energy / episode duration
  smoothness      -mean_t ||a_t - a_{t-1}||_2                     (action smoothness = negative change in action)
  max_action      max_t max_j |a_t|                               (maximum action value)
  vanilla_return  sum_t of the reward without the barrier term
  barrier_return  sum_t of the barrier term (0 for the vanilla arm)
  barrier_h_return / barrier_hdot_return   the gamma*h and the h_dot summands of barrier_return (analytic-h_dot terms)
  hdot_alias      sum_t h_dot_t dt - (h_T - h_1): zero if h_dot were the exact derivative along the trajectory; h_dot is
                  sampled once per 20 ms control step, so a positive value means the policy collects h_dot reward that
                  the motion between samples does not pay for
  near_limit_frac fraction of steps with any joint within 0.2 rad of its limit
  tilt_sq         mean_t ||g_xy||^2 (projected gravity: body roll/pitch away from level; = pitch_err_sq at a zero command)
  base_height     mean_t base height above the (flat) ground
  ret_<term>      sum_t of each reward term (e.g. ret_dof_torques_l2, the torque penalty of batch 5)
With walk-these-ways' multiplicative rule (batch 6, bf_go1/mult_env.py) the reward is not a sum of terms:
  vanilla_return  sum_t of the vanilla rule r_pos exp(r_neg / sigma) over the non-barrier terms, i.e. the vanilla reward
                  of the visited states, the same function for every arm (Fig. 8)
  barrier_return  sum_t of (total reward - vanilla reward): what the barrier terms change
  barrier_<q>_h_return / barrier_<q>_hdot_return   the gamma*h and h_dot summands of each barrier term (q = pos / vel)
  barrier_neg_frac  fraction of steps on which a barrier term is negative, i.e. sits in r_neg
  neg_factor      mean_t exp(r_neg / sigma), the factor the negative terms multiply r_pos by
  pitch_reward    with no track_pitch_exp term, exp(-err / 0.15^2) as in batches 3-4 (the angle-tracking panel)
Gait (the feet of the contact sensor, contact = net force > 1 N over the sensor history, as Isaac Lab's feet terms):
  stance_foot_speed  mean_t of the mean horizontal speed of the feet in contact (sliding)
  foot_air_frac      mean_t fraction of the feet in the air
  step_air_time      mean air time of the steps that end in the episode (touchdowns)
  touchdown_rate     touchdowns per second, all feet
  gait_match         with walk-these-ways' gait clock (batch 8): fraction of feet whose contact agrees with the clock's
                     desired contact state (desired > 0.5)
The pitch and height metrics need the body_pitch / body_height commands (batches 1-4); batch 5 has neither. With a
velocity scale s on q_dot (batch 5: 0.05), an exact h_dot part would add up to s * (h_T - h_1), and hdot_alias
subtracts that.
State-based terms skip the step on which an env resets, because the state read after env.step() is already the
new episode's. Everything else (rewards, actions, energy) is taken before the reset.
"""

from __future__ import annotations

import gymnasium as gym
import torch

from .mdp import height_error_sq, pitch_error_sq

NEAR_LIMIT = 0.2


class MetricsWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, barrier_prefix: str = "barrier"):
        super().__init__(env)
        u = env.unwrapped
        self._u = u
        n, dev = u.num_envs, u.device
        self._robot = u.scene["robot"]
        lim = self._robot.data.joint_pos_limits
        self._q_min, self._q_max = lim[..., 0].clone(), lim[..., 1].clone()
        self._act_term = u.action_manager.get_term("joint_pos")
        names = u.reward_manager.active_terms
        self._term_names = list(names)
        # every barrier-shaping term (barrier_exp, barrier_quad, barrier); the rest is the vanilla reward
        self._barrier_idx = [i for i, t in enumerate(names) if t.startswith(barrier_prefix)]
        cmds = u.command_manager.active_terms
        self._has_pitch, self._has_height = "body_pitch" in cmds, "body_height" in cmds
        self._pitch_std = u.reward_manager.get_term_cfg("track_pitch_exp").params["std"] if "track_pitch_exp" in names else 0.15
        rm = u.reward_manager
        self._mult = hasattr(rm, "vanilla_reward")  # walk-these-ways' multiplicative rule (batch 6)
        # weight of each barrier term by quantity, for the per-quantity parts that barrier_exp_fd leaves in env._bf_parts
        self._qw = {t[len("barrier_"):]: rm.get_term_cfg(t).weight for t in names if t.startswith("barrier_")}
        keys = ["vel_err_sq", "yaw_err_sq", "near_limit", "tilt_sq", "base_height"]
        self._cs = u.scene.sensors.get("contact_forces")
        if self._cs is not None:
            self._feet_s, _ = self._cs.find_bodies(".*_foot")
            self._feet_r, _ = self._robot.find_bodies(".*_foot")
            keys += ["stance_foot_speed", "foot_air_frac"]
            if getattr(u, "gait", None) is not None:
                from .mdp.gait import FEET as GAIT_FEET

                self._feet_g, _ = self._cs.find_bodies(GAIT_FEET, preserve_order=True)
                keys.append("gait_match")
        if self._has_pitch:
            keys += ["pitch_err_sq"] + (["pitch_reward"] if self._pitch_std is not None else [])
        if self._has_height:
            keys.append("height_err_sq")
        self._state_keys = keys

        z = lambda: torch.zeros(n, device=dev)
        self._state = {k: z() for k in keys}
        self._term_ret = torch.zeros(n, len(names), device=dev)
        self._state_n = z()
        self._smooth, self._smooth_n = z(), z()
        self._max_action = z()
        self._vanilla, self._barrier = z(), z()
        self._bh, self._bhd, self._h_first, self._h_last = z(), z(), z(), z()
        self._negf, self._bneg = z(), z()
        self._td_air, self._td_n = z(), z()
        self._bq = {q: (z(), z()) for q in self._qw}  # per barrier quantity: (h part, h_dot part) returns
        # h at the first sample of the (possibly partial: rsl_rl starts at random episode lengths) episode
        self._h_set = torch.zeros(n, dtype=torch.bool, device=dev)
        self._barrier_w = u.reward_manager.get_term_cfg(names[self._barrier_idx[0]]).weight if self._barrier_idx else 0.0
        self._len = z()
        self._prev_action = torch.zeros(n, u.action_manager.total_action_dim, device=dev)

    def step(self, action):
        u = self._u
        a = action.to(u.device)
        first = u.episode_length_buf == 0  # first step of an episode (before this env.step increments it)

        obs, rew, terminated, truncated, extras = self.env.step(action)
        done = terminated | truncated

        # -- reward split (reward manager buffers are filled before the reset)
        rm = u.reward_manager
        step_rew = rm._step_reward * u.step_dt
        if self._mult:
            self._vanilla += rm.vanilla_reward
            self._barrier += rew - rm.vanilla_reward
            self._negf += torch.exp(rm.neg_buf / rm.sigma)
            if self._barrier_idx:
                self._bneg += (step_rew[:, self._barrier_idx] < 0).any(dim=1).float()
        else:
            barrier = step_rew[:, self._barrier_idx].sum(dim=1) if self._barrier_idx else torch.zeros_like(rew)
            self._barrier += barrier
            self._vanilla += rew - barrier
        self._term_ret += step_rew
        parts = getattr(u, "_bf_barrier_parts", None)  # (h, h_dot) of this step, before any reset
        qparts = getattr(u, "_bf_parts", None)  # batch 6: {quantity: (gamma h, h_dot)}
        if qparts and self._barrier_idx:
            hw = sum(self._qw.get(q, 1.0) * p[0] for q, p in qparts.items())
            parts, w = (hw, sum(self._qw.get(q, 1.0) * p[1] for q, p in qparts.items())), 1.0
            for q, p in qparts.items():
                if q in self._bq:
                    self._bq[q][0].add_(self._qw[q] * p[0] * u.step_dt)
                    self._bq[q][1].add_(self._qw[q] * p[1] * u.step_dt)
        else:
            w = self._barrier_w
        if parts is not None and self._barrier_idx:
            h = parts[0] * w * u.step_dt
            self._bh += h
            self._bhd += parts[1] * w * u.step_dt
            self._h_first = torch.where(self._h_set, self._h_first, parts[0] * w)
            self._h_set[:] = True
            self._h_last = parts[0] * w

        # -- actions
        delta = torch.linalg.norm(a - self._prev_action, dim=1)
        ok = ~first
        self._smooth += torch.where(ok, delta, torch.zeros_like(delta))
        self._smooth_n += ok.float()
        self._max_action = torch.maximum(self._max_action, a.abs().max(dim=1).values)
        self._prev_action = a.clone()
        self._len += 1

        # -- state metrics, only where the state still belongs to the episode
        live = (~done).float()
        cmd = u.command_manager.get_command("base_velocity")
        v = self._robot.data.root_lin_vel_b
        w = self._robot.data.root_ang_vel_b
        q = self._robot.data.joint_pos
        vals = {
            "vel_err_sq": torch.sum(torch.square(cmd[:, :2] - v[:, :2]), dim=1),
            "yaw_err_sq": torch.square(cmd[:, 2] - w[:, 2]),
            "near_limit": (((q - self._q_min) < NEAR_LIMIT) | ((self._q_max - q) < NEAR_LIMIT)).any(dim=1).float(),
            "tilt_sq": torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1),
            "base_height": self._robot.data.root_pos_w[:, 2],
        }
        if self._has_pitch:
            vals["pitch_err_sq"] = pitch_error_sq(u)
            if self._pitch_std is not None:
                vals["pitch_reward"] = torch.exp(-vals["pitch_err_sq"] / self._pitch_std**2)
        if self._has_height:
            vals["height_err_sq"] = height_error_sq(u)
        if self._cs is not None:
            contact = self._cs.data.net_forces_w_history[:, :, self._feet_s, :].norm(dim=-1).max(dim=1)[0] > 1.0
            speed = self._robot.data.body_lin_vel_w[:, self._feet_r, :2].norm(dim=-1)
            vals["stance_foot_speed"] = (speed * contact).sum(1) / contact.sum(1).clamp(min=1)
            vals["foot_air_frac"] = (~contact).float().mean(1)
            if "gait_match" in self._state_keys:
                cg = self._cs.data.net_forces_w_history[:, :, self._feet_g, :].norm(dim=-1).max(dim=1)[0] > 1.0
                vals["gait_match"] = (cg == (u.gait.desired_contact > 0.5)).float().mean(1)
            first = self._cs.compute_first_contact(u.step_dt)[:, self._feet_s].float()
            self._td_air += (self._cs.data.last_air_time[:, self._feet_s] * first).sum(1) * live
            self._td_n += first.sum(1) * live
        for k, val in vals.items():
            self._state[k] += val * live
        self._state_n += live

        # -- episode ends
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # the action term stashes the episode's energy when it resets
            energy_done = self._act_term.last_episode_energy[ids]
            dur = self._len[ids] * u.step_dt
            n_state = self._state_n[ids].clamp(min=1)
            log = {
                "BF/energy": energy_done.mean().item(),
                "BF/power": (energy_done / dur).mean().item(),
                "BF/smoothness": (-self._smooth[ids] / self._smooth_n[ids].clamp(min=1)).mean().item(),
                "BF/max_action": self._max_action[ids].mean().item(),
                "BF/vanilla_return": self._vanilla[ids].mean().item(),
                "BF/barrier_return": self._barrier[ids].mean().item(),
                "BF/episode_length_s": dur.mean().item(),
            }
            if parts is not None and self._barrier_idx:
                log["BF/barrier_h_return"] = self._bh[ids].mean().item()
                log["BF/barrier_hdot_return"] = self._bhd[ids].mean().item()
                scale = getattr(u, "_bf_hdot_scale", 1.0)
                log["BF/hdot_alias"] = (self._bhd[ids] - scale * (self._h_last[ids] - self._h_first[ids])).mean().item()
            for q, (bh, bhd) in self._bq.items():
                log[f"BF/barrier_{q}_h_return"] = bh[ids].mean().item()
                log[f"BF/barrier_{q}_hdot_return"] = bhd[ids].mean().item()
            if self._mult:
                log["BF/neg_factor"] = (self._negf[ids] / self._len[ids].clamp(min=1)).mean().item()
                if self._barrier_idx:
                    log["BF/barrier_neg_frac"] = (self._bneg[ids] / self._len[ids].clamp(min=1)).mean().item()
            if self._cs is not None:
                log["BF/step_air_time"] = (self._td_air[ids].sum() / self._td_n[ids].sum().clamp(min=1)).item()
                log["BF/touchdown_rate"] = (self._td_n[ids] / dur).mean().item()
            for i, t in enumerate(self._term_names):
                log[f"BF/ret_{t}"] = self._term_ret[ids, i].mean().item()
            for k in self._state_keys:
                name = "near_limit_frac" if k == "near_limit" else k
                log[f"BF/{name}"] = (self._state[k][ids] / n_state).mean().item()
            extras.setdefault("log", {}).update(log)

            for buf in (*self._state.values(), self._state_n, self._smooth, self._smooth_n, self._max_action,
                        self._vanilla, self._barrier, self._len, self._bh, self._bhd, self._term_ret, self._negf,
                        self._bneg, self._td_air, self._td_n, *[b for pair in self._bq.values() for b in pair]):
                buf[ids] = 0.0
            self._prev_action[ids] = 0.0
            self._h_set[ids] = False
        return obs, rew, terminated, truncated, extras
