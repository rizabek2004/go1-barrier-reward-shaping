"""PPO settings: Isaac Lab's Go1 flat PPO config, 2500 iterations (paper §VI-A), asymmetric actor-critic."""

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.go1.agents.rsl_rl_ppo_cfg import (
    UnitreeGo1FlatPPORunnerCfg,
)


@configclass
class BfGo1PPORunnerCfg(UnitreeGo1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 2500
        self.save_interval = 100
        self.experiment_name = "bf_go1"
        # actor: hardware-measurable obs with history; critic: privileged obs
        self.obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        # walk-these-ways clips actions to +-10 (Cfg.normalization.clip_actions)
        self.clip_actions = 10.0
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]


@configclass
class BfGo1AnymalPPORunnerCfg(BfGo1PPORunnerCfg):
    """Batch 5 (ANYMAL_BF_TO_ISAACLAB_GO1.md): the same PPO, but the shipped Go1 flat task has no "critic" observation
    group, so the critic reads the policy observation (symmetric actor-critic, as Isaac Lab's Go1 task trains)."""

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"policy": ["policy"], "critic": ["policy"]}
