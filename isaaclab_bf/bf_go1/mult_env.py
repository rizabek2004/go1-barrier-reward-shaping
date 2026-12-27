"""walk-these-ways' multiplicative reward rule for the manager-based env (batch 6).

walk-these-ways (go1_gym/envs/base/legged_robot.py, compute_reward with only_positive_rewards_ji22_style; the Go1 config
in scripts/train.py sets sigma_rew_neg = 0.02) combines its terms as

    r = r_pos * exp(r_neg / sigma),   r_pos = sum of the positive terms,  r_neg = sum of the negative terms,

where every term is scale * dt * f(state). walk-these-ways sorts a term into r_pos or r_neg by the sign of its sum over
all envs. Here each term is sorted per env: the same thing for every fixed-sign term (the tracking kernels, the
orientation and height penalties), and it puts a barrier term, whose sign depends on the state, into r_pos where it is
positive and into r_neg where it is negative.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager


class MultiplicativeRewardManager(RewardManager):
    """RewardManager whose compute() returns r_pos * exp(r_neg / sigma) instead of the sum of the terms.

    Per term, _step_reward and _episode_sums keep the term's own (additive) value as in Isaac Lab. Also kept per step:
      pos_buf, neg_buf     r_pos and r_neg
      vanilla_reward       the same rule over the terms whose name does not start with barrier_prefix, i.e. the vanilla
                           reward of the state, which Fig. 8 compares across arms
    """

    def __init__(self, cfg, env, sigma: float, barrier_prefix: str = "barrier"):
        super().__init__(cfg, env)
        self.sigma = sigma
        self.barrier_mask = torch.tensor([n.startswith(barrier_prefix) for n in self._term_names], device=self.device,
                                         dtype=torch.bool)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.pos_buf, self.neg_buf, self.vanilla_reward = z(), z(), z()

    def reset(self, env_ids=None):
        extras = super().reset(env_ids)
        if getattr(self._env, "gait", None) is not None:  # batch 8: the gait clock restarts with the episode
            self._env.gait.reset(slice(None) if env_ids is None else env_ids)
        return extras

    def compute(self, dt: float) -> torch.Tensor:
        if getattr(self._env, "gait", None) is not None:  # walk-these-ways advances the clock before the rewards
            self._env.gait.step(dt)
        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue
            value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
            self._episode_sums[name] += value
            self._step_reward[:, term_idx] = value / dt
        values = self._step_reward * dt
        pos, neg = values.clamp(min=0.0), values.clamp(max=0.0)
        self.pos_buf[:] = pos.sum(dim=1)
        self.neg_buf[:] = neg.sum(dim=1)
        self._reward_buf[:] = self.pos_buf * torch.exp(self.neg_buf / self.sigma)
        van = ~self.barrier_mask
        self.vanilla_reward[:] = pos[:, van].sum(dim=1) * torch.exp(neg[:, van].sum(dim=1) / self.sigma)
        return self._reward_buf


class BfMultRewardEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with the multiplicative reward rule; sigma is cfg.sigma_rew_neg. With cfg.gait_frequency set
    (batch 8) it also runs walk-these-ways' gait clock (env.gait), created before the managers because the clock
    observation is evaluated when the observation manager is built."""

    def load_managers(self):
        if getattr(self.cfg, "gait_frequency", None):
            from .mdp.gait import GaitClock

            c = self.cfg
            self.gait = GaitClock(self.num_envs, self.device, c.gait_frequency, c.gait_phase, c.gait_offset,
                                  c.gait_bound, c.gait_duration, c.gait_kappa)
        super().load_managers()
        self.reward_manager = MultiplicativeRewardManager(self.cfg.rewards, self, sigma=self.cfg.sigma_rew_neg)
        print(f"[INFO] Reward Manager replaced: r = r_pos * exp(r_neg / {self.cfg.sigma_rew_neg})", self.reward_manager)
