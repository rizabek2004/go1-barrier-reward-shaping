"""Which commands does a policy fall under, and how well does it track when it does not fall? One episode of N envs
(nominal physics, the training command distribution, deterministic policy, as rollout.py --mode eval); for every env
whose episode ends early (base contact), the time of the fall and the commands at that moment (base velocity x / y /
yaw rate, body pitch, body height) and over the second before it. Also the four tracking errors of MetricsWrapper
(per-env episode means while the episode lasts, then the mean over envs), over all envs and over the envs that did not
fall, and their mean per 1 s window over the envs without a fall (where in the episode the errors arise). Writes
results/fall_diag/<run>.json (--tag adds a suffix).
Usage: python diag_falls.py --task BF-Go1-Trot-BfPos-v0 --checkpoint logs/rsl_rl/bf_go1/<run>/model_2499.pt \
         --num_envs 1024 --device cpu --headless
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tag", default="")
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
from bf_go1.mdp import height_error_sq, pitch_error_sq  # noqa: E402


def main():
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg.seed = args_cli.seed
    bf_go1.apply_run_reward_params(cfg, args_cli.checkpoint)
    bf_go1.set_nominal(cfg)  # nominal physics (the sim-to-real batch 10 trains with domain randomization)
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    u = env.unwrapped
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(venv, agent_cfg.to_dict(), log_dir=None, device=u.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=u.device)
    cm = u.command_manager
    names = [n for n in ("base_velocity", "body_pitch", "body_height") if n in cm.active_terms]

    def commands():
        return torch.cat([cm.get_command(n)[:, :3] if n == "base_velocity" else cm.get_command(n)[:, :1] for n in names], 1)

    robot = u.scene["robot"]
    keys = ["vel_err_sq", "yaw_err_sq"] + (["pitch_err_sq"] if "body_pitch" in names else []) + (["height_err_sq"] if "body_height" in names else [])
    err = {k: torch.zeros(u.num_envs, device=u.device) for k in keys}
    prof = {k: [] for k in keys}  # per step: the error of every env (kept to split by fall at the end)
    n_live = torch.zeros(u.num_envs, device=u.device)
    obs, _ = venv.reset()
    hist, falls, ended = [], [], torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(int(u.max_episode_length) - 1):  # stay inside the first episode
            c = commands().clone()
            hist = (hist + [c])[-50:]  # the last second of commands (50 control steps)
            obs, _, dones, _ = venv.step(policy(obs))
            live = (~dones.bool() & ~ended).float()  # MetricsWrapper's states: after the step, before any reset
            cmd = cm.get_command("base_velocity")
            vals = {"vel_err_sq": torch.sum(torch.square(cmd[:, :2] - robot.data.root_lin_vel_b[:, :2]), dim=1),
                    "yaw_err_sq": torch.square(cmd[:, 2] - robot.data.root_ang_vel_b[:, 2])}
            if "pitch_err_sq" in err:
                vals["pitch_err_sq"] = pitch_error_sq(u)
            if "height_err_sq" in err:
                vals["height_err_sq"] = height_error_sq(u)
            for key in keys:
                err[key] += vals[key] * live
                prof[key].append((vals[key] * live).clone())
            n_live += live
            new = dones.bool() & ~ended & u.termination_manager.terminated
            fell |= new
            for i in torch.nonzero(new).flatten().tolist():
                h = torch.stack([x[i] for x in hist])
                falls.append({"env": i, "t_s": round((k + 1) * u.step_dt, 2), "cmd_at_fall": [round(v, 3) for v in c[i].tolist()],
                              "cmd_mean_last_s": [round(v, 3) for v in h.mean(0).tolist()],
                              "cmd_absmax_last_s": [round(v, 3) for v in h.abs().max(0).values.tolist()]})
            ended |= dones.bool()
    run = os.path.basename(os.path.dirname(os.path.abspath(args_cli.checkpoint))).split("_", 2)[-1]
    per_env = {key: err[key] / n_live.clamp(min=1) for key in keys}
    # time profile over the envs that never fall: mean error per 1 s window
    win = int(round(1.0 / u.step_dt))
    profile = {}
    for key in keys:
        x = torch.stack(prof[key])[:, ~fell]  # (steps, envs without a fall)
        n = x.shape[0] // win
        profile[key] = [float(v) for v in x[: n * win].reshape(n, win, -1).mean(dim=(1, 2))]
    ok = ~fell
    tracking = {key: {"all": float(v.mean()), "no_fall": float(v[ok].mean()), "fall": float(v[fell].mean()) if fell.any() else None}
                for key, v in per_env.items()}
    out = {"run": run, "checkpoint": os.path.abspath(args_cli.checkpoint), "envs": u.num_envs, "tracking": tracking,
           "profile_1s_windows_no_fall": profile,
           "command_layout": "vx, vy, yaw rate" + (", pitch" if "body_pitch" in names else "") + (", height" if "body_height" in names else ""),
           "falls": len(falls), "fall_list": falls}
    od = os.path.join(os.environ.get("BF_RESULTS", os.path.join(HERE, "results")), "fall_diag")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, f"{run}{'_' + args_cli.tag if args_cli.tag else ''}.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
