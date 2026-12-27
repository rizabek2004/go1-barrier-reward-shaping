import gymnasium as gym

_ENTRY = "isaaclab.envs:ManagerBasedRLEnv"
_AGENT = f"{__name__}.agent_cfg:BfGo1PPORunnerCfg"
_AGENT_ANYMAL = f"{__name__}.agent_cfg:BfGo1AnymalPPORunnerCfg"

# BF-Go1-{arm}-v0: paper's three-component vanilla reward (batch 3); BF-Go1-{arm}-Reg-v0: + Isaac Lab regularizers
# (batch 2); BF-Go1-NoDR-{arm}-v0: no domain randomization, exp and quad barriers with analytic h_dot (batch 4)
for arm, cls in (("Vanilla", "BfGo1VanillaEnvCfg"), ("Barrier", "BfGo1BarrierEnvCfg"),
                 ("Vanilla-Reg", "BfGo1VanillaRegEnvCfg"), ("Barrier-Reg", "BfGo1BarrierRegEnvCfg"),
                 ("NoDR-Vanilla", "BfGo1NoDRVanillaEnvCfg"), ("NoDR-BfExp", "BfGo1NoDRBfExpEnvCfg"),
                 ("NoDR-BfQuad", "BfGo1NoDRBfQuadEnvCfg")):
    gym.register(
        id=f"BF-Go1-{arm}-v0",
        entry_point=_ENTRY,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{cls}", "rsl_rl_cfg_entry_point": _AGENT},
    )
    gym.register(
        id=f"BF-Go1-{arm}-Play-v0",
        entry_point=_ENTRY,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{cls}_PLAY", "rsl_rl_cfg_entry_point": _AGENT},
    )

# BF-Go1-Anymal{Vanilla,Bf}-v0: the reward of the authors' ANYmal code on Isaac Lab's Go1 flat task (batch 5,
# ANYMAL_BF_TO_ISAACLAB_GO1.md)
for arm, cls in (("AnymalVanilla", "Go1AnymalVanillaEnvCfg"), ("AnymalBf", "Go1AnymalBfEnvCfg")):
    for suffix, cls_suffix in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"BF-Go1-{arm}{suffix}-v0",
            entry_point=_ENTRY,
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{cls}{cls_suffix}", "rsl_rl_cfg_entry_point": _AGENT_ANYMAL},
        )

# BF-Go1-Wtw-{Vanilla,BfPos,BfPosVel}-v0: the paper's three components with walk-these-ways' multiplicative reward
# rule (bf_go1/mult_env.py) on batch 4's task; barrier on joint angles / on joint angles and angular velocities (batch 6)
# BF-Go1-Gait-{...}-v0: the same + feet_slide and feet_air_time against sliding, vibrating feet (batch 7)
# BF-Go1-Trot-{...}-v0: batch 6 + walk-these-ways' gait clock and gait terms, fixed trot (batch 8)
# BF-Go1-TrotNR-{...}-v0: batch 8 without the Raibert foot-placement term (batch 9)
# BF-Go1-TrotDR-{...}-v0: batch 9 + walk-these-ways' domain randomization, for sim-to-real (batch 10)
for arm, cls in (("Wtw-Vanilla", "BfGo1WtwVanillaEnvCfg"), ("Wtw-BfPos", "BfGo1WtwBfPosEnvCfg"),
                 ("Wtw-BfPosVel", "BfGo1WtwBfPosVelEnvCfg"), ("Gait-Vanilla", "BfGo1GaitVanillaEnvCfg"),
                 ("Gait-BfPos", "BfGo1GaitBfPosEnvCfg"), ("Gait-BfPosVel", "BfGo1GaitBfPosVelEnvCfg"),
                 ("Trot-Vanilla", "BfGo1TrotVanillaEnvCfg"), ("Trot-BfPos", "BfGo1TrotBfPosEnvCfg"),
                 ("Trot-BfPosVel", "BfGo1TrotBfPosVelEnvCfg"), ("TrotNR-Vanilla", "BfGo1TrotNRVanillaEnvCfg"),
                 ("TrotNR-BfPos", "BfGo1TrotNRBfPosEnvCfg"), ("TrotNR-BfPosVel", "BfGo1TrotNRBfPosVelEnvCfg"),
                 ("TrotDR-Vanilla", "BfGo1TrotDRVanillaEnvCfg"), ("TrotDR-BfPos", "BfGo1TrotDRBfPosEnvCfg"),
                 ("TrotDR-BfPosVel", "BfGo1TrotDRBfPosVelEnvCfg")):
    for suffix, cls_suffix in (("", ""), ("-Play", "_PLAY")):
        gym.register(
            id=f"BF-Go1-{arm}{suffix}-v0",
            entry_point=f"{__name__}.mult_env:BfMultRewardEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{cls}{cls_suffix}", "rsl_rl_cfg_entry_point": _AGENT},
        )

# diagnostic ablation of batch 1 (regularized vanilla reward without domain randomization)
gym.register(
    id="BF-Go1-Vanilla-NoDR-v0",
    entry_point=_ENTRY,
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:BfGo1VanillaNoDREnvCfg", "rsl_rl_cfg_entry_point": _AGENT},
)


def arm_of_task(task: str) -> str:
    """Run-name prefix of a task: vanilla / barrier (batches 2-3) / bfexp / bfquad (batch 4) / anymalvanilla /
    anymalbf (batch 5) / wtwvanilla / wtwbfpos / wtwbfposvel (batch 6) / gaitvanilla / gaitbfpos / gaitbfposvel (batch 7)."""
    for key, arm in (("TrotDR-BfPosVel", "trotdrbfposvel"), ("TrotDR-BfPos", "trotdrbfpos"), ("TrotDR-Vanilla", "trotdrvanilla"),
                     ("TrotNR-BfPosVel", "trotnrbfposvel"), ("TrotNR-BfPos", "trotnrbfpos"), ("TrotNR-Vanilla", "trotnrvanilla"),
                     ("Trot-BfPosVel", "trotbfposvel"), ("Trot-BfPos", "trotbfpos"), ("Trot-Vanilla", "trotvanilla"),
                     ("Gait-BfPosVel", "gaitbfposvel"), ("Gait-BfPos", "gaitbfpos"), ("Gait-Vanilla", "gaitvanilla"),
                     ("Wtw-BfPosVel", "wtwbfposvel"), ("Wtw-BfPos", "wtwbfpos"), ("Wtw-Vanilla", "wtwvanilla"),
                     ("AnymalVanilla", "anymalvanilla"), ("AnymalBf", "anymalbf"), ("BfQuad", "bfquad"),
                     ("BfExp", "bfexp"), ("Barrier", "barrier")):
        if key in task:
            return arm
    return "vanilla"


def apply_run_reward_params(cfg, checkpoint: str) -> list[str]:
    """Copy the barrier terms' parameters and weights from a run's params/env.yaml onto an env cfg.

    The batch-6 tuning runs override delta_a / delta_b on the command line (Hydra), so evaluating a checkpoint with the
    registered defaults would log a different barrier than the one it trained with. Returns what was changed.
    """
    import os

    import yaml

    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "params", "env.yaml")
    if not os.path.exists(path):
        return []
    saved = yaml.unsafe_load(open(path))["rewards"]
    changed = []
    for name, term in saved.items():
        live = getattr(cfg.rewards, name, None)
        if term is None or live is None or not name.startswith("barrier"):
            continue
        if live.weight != term["weight"]:
            changed.append(f"{name}.weight {live.weight} -> {term['weight']}")
            live.weight = term["weight"]
        for k in ("A", "B", "gamma", "quantity", "vel_scale"):
            if k in term.get("params", {}) and k in live.params and live.params[k] != term["params"][k]:
                changed.append(f"{name}.{k} {live.params[k]} -> {term['params'][k]}")
                live.params[k] = term["params"][k]
    return changed


def set_nominal(cfg):
    """Nominal physics. The batch-4 (NoDR) tasks train with exactly these values and have no DR events to neutralize.
    A task that does not randomize friction (batches 4 and 5) keeps its own fixed value (batch 5: Isaac Lab's 0.8 / 0.6)."""
    ev = cfg.events
    pm = ev.physics_material.params
    if any(pm[k][0] != pm[k][1] for k in ("static_friction_range", "dynamic_friction_range", "restitution_range")):
        pm.update({"static_friction_range": (1.0, 1.0), "dynamic_friction_range": (1.0, 1.0), "restitution_range": (0.0, 0.0)})
    if ev.add_base_mass is not None:
        ev.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
    if getattr(ev, "motor_strength", None) is not None:
        ev.motor_strength.params["strength_range"] = (1.0, 1.0)
    if getattr(ev, "gravity_reset", None) is not None:
        ev.gravity_reset.params["offset_range"] = (0.0, 0.0)
    ev.gravity_interval = None
    ev.motor_strength_interval = None  # sim-to-real tasks re-draw strength and offset every 4 s
    ev.motor_offset_interval = None
    cfg.actions.joint_pos.motor_offset_range = (0.0, 0.0)  # the fixed lag stays: it models the hardware's latency
    cfg.observations.policy.enable_corruption = False  # no sensor noise (the sim-to-real tasks train with it)
