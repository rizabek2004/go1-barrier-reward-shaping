"""Where does each policy's energy (eq. 13) go? Per joint type (hip / thigh / calf): energy sum |tau q_dot| dt over
one episode at the physics rate (exactly the `energy` metric of the training logs and eval), mean |tau|, mean |q_dot|
and the mean joint angle, plus the time each joint type spends pressed against its limit (within 0.01 rad), where
PhysX's limit constraint and not the motor carries load. One 20 s episode of N envs at nominal physics with the
training command distribution, like diag_hdot.py. Writes results/power_diag/<run>.json.
Usage: python diag_power.py --task BF-Go1-NoDR-BfQuad-v0 --checkpoint logs/rsl_rl/bf_go1/<run>/model_2499.pt --headless
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app = AppLauncher(args_cli).app

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bf_go1  # noqa: F401, E402

KINDS = ("hip", "thigh", "calf")


def main():
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg.seed = args_cli.seed
    bf_go1.apply_run_reward_params(cfg, args_cli.checkpoint)  # the barrier the run trained with
    bf_go1.set_nominal(cfg)  # nominal physics (batches 5 and 10 train with domain randomization)
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    u = env.unwrapped
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(venv, agent_cfg.to_dict(), log_dir=None, device=u.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    robot = u.scene["robot"]
    lo, hi = robot.data.joint_pos_limits[..., 0], robot.data.joint_pos_limits[..., 1]
    kind = [n.split("_")[1] for n in robot.joint_names]
    pdt = u.physics_dt

    # per env and joint, accumulated after every physics step (scene.update runs once per physics step)
    acc = {k: torch.zeros(u.num_envs, robot.num_joints, device=u.device) for k in ("energy", "abs_tau", "abs_qd", "q", "at_limit")}
    n_steps = [0]
    orig_update = u.scene.update

    def update(dt):
        orig_update(dt)
        tau, qd, q = robot.data.applied_torque, robot.data.joint_vel, robot.data.joint_pos
        acc["energy"] += (tau * qd).abs() * pdt
        acc["abs_tau"] += tau.abs()
        acc["abs_qd"] += qd.abs()
        acc["q"] += q
        acc["at_limit"] += (torch.minimum(q - lo, hi - q) < 0.01).float()
        n_steps[0] += 1

    obs, _ = venv.reset()
    for v in acc.values():
        v.zero_()
    n_steps[0] = 0
    u.scene.update = update
    steps = int(u.max_episode_length) - 1  # stay inside one episode (the last step resets)
    alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = venv.step(policy(obs))
            alive &= ~dones.bool()
    u.scene.update = orig_update

    n = n_steps[0]
    run = os.path.basename(os.path.dirname(os.path.abspath(args_cli.checkpoint))).split("_", 2)[-1]
    out = {"run": run, "checkpoint": os.path.abspath(args_cli.checkpoint), "task": args_cli.task, "envs": int(alive.sum()),
           "episode_s": n * pdt, "energy_total": float(acc["energy"][alive].sum(1).mean()), "by_kind": {}}
    for k in KINDS:
        idx = [i for i, kk in enumerate(kind) if kk == k]
        sel = lambda x: x[alive][:, idx]  # noqa: E731
        out["by_kind"][k] = {
            "energy": float(sel(acc["energy"]).sum(1).mean()),  # J per episode, summed over the 4 joints of this type
            "mean_abs_tau": float(sel(acc["abs_tau"]).mean() / n),  # N m, per joint
            "mean_abs_qdot": float(sel(acc["abs_qd"]).mean() / n),  # rad/s, per joint
            "mean_q": float(sel(acc["q"]).mean() / n),  # rad (hips: sign differs left/right, see mean_abs_q)
            "mean_abs_q": float(sel(acc["q"]).abs().mean() / n),
            "frac_within_0.01rad_of_limit": float(sel(acc["at_limit"]).mean() / n),
        }
    od = os.path.join(os.environ.get("BF_RESULTS", os.path.join(HERE, "results")), "power_diag")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"{run}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("[POWER] wrote", path)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
