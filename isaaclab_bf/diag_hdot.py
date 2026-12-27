"""Where does the analytic h_dot's surplus (BF/hdot_alias) come from?

The reward samples h_dot = h'(q) q_dot once per 20 ms control step (eq. 9, q_dot = the measured joint velocity). Summed
over an episode, sum_k h_dot_k dt should equal h(q_T) - h(q_1) if the samples represented the motion. This script
records q and q_dot at every physics step (200 Hz, 4 per control step) for one episode of N envs (nominal physics,
training command distribution) and, for both barrier forms (whatever the task trained with), splits the surplus

    alias_k = h'(q_k) q_dot_k dt - (h(q_k) - h(q_{k-1}))
            = h'(q_k) (q_dot_k dt - dq_k)      "velocity sampling": end-of-step velocity vs. the step's mean velocity
            + (h'(q_k) dq_k - dh_k)            "curvature": exactly -A dq_k^2 <= 0 for h_quad (h'' = -2A)

by joint type and by distance to the joint limit. The same sum taken over every physics step (h' at the step's midpoint
times the step's end velocity: PhysX advances q by q_dot_end * dt, up to impact and limit corrections) shows how much of
the surplus is the 50 Hz sampling. It also keeps the 200 Hz trace of one env for a figure. Writes
results/hdot_diag/<run>.json and <run>_trace.npz.
Usage: python diag_hdot.py --task BF-Go1-NoDR-BfQuad-v0 --checkpoint logs/rsl_rl/bf_go1/<run>/model_2499.pt --headless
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
parser.add_argument("--tag", default="", help="suffix of the output files (e.g. it400 for an early checkpoint)")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app = AppLauncher(args_cli).app

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bf_go1  # noqa: F401, E402
from bf_go1.env_cfg import BARRIER_A, BARRIER_B, QUAD_A  # noqa: E402

MARGIN_BINS = [0.0, 0.1, 0.2, 0.5, np.inf]  # rad, distance of q_k to the nearer joint limit


def h_and_grad(form, q, lo, hi):
    if form == "quad":
        return QUAD_A * (q - hi) * (lo - q), QUAD_A * (lo + hi - 2.0 * q)
    e_hi, e_lo = torch.exp(BARRIER_B * (q - hi)), torch.exp(BARRIER_B * (lo - q))
    return BARRIER_A * (1.0 - e_hi - e_lo), BARRIER_A * BARRIER_B * (e_lo - e_hi)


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
    names = list(robot.joint_names)
    kind = [n.split("_")[1] for n in names]  # hip / thigh / calf
    sub = u.cfg.decimation
    dt, pdt = u.step_dt, u.physics_dt

    # record q, q_dot after every physics step (scene.update runs once per physics step, before any reset)
    rec_q, rec_qd = [], []
    orig_update = u.scene.update

    def update(dt):
        orig_update(dt)
        rec_q.append(robot.data.joint_pos.clone())
        rec_qd.append(robot.data.joint_vel.clone())

    u.scene.update = update
    obs, _ = venv.reset()
    rec_q.clear(), rec_qd.clear()
    steps = int(u.max_episode_length) - 1  # the last step of the episode resets; stay inside one episode
    alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = venv.step(policy(obs))
            alive &= ~dones.bool()
    u.scene.update = orig_update
    with torch.inference_mode():
        out = analyse(Q=torch.stack(rec_q), QD=torch.stack(rec_qd), alive=alive, lo=lo, hi=hi, kind=kind, sub=sub, dt=dt, pdt=pdt)
    od = os.path.join(os.environ.get("BF_RESULTS", os.path.join(HERE, "results")), "hdot_diag")
    os.makedirs(od, exist_ok=True)
    tag = f"_{args_cli.tag}" if args_cli.tag else ""
    path = os.path.join(od, f"{out['run']}{tag}.json")
    json.dump(out, open(path, "w"), indent=2)
    Q, QD = torch.stack(rec_q)[:, alive], torch.stack(rec_qd)[:, alive]
    np.savez_compressed(os.path.join(od, f"{out['run']}{tag}_trace.npz"), q=Q[:, 0].cpu().numpy(), qd=QD[:, 0].cpu().numpy(),
                        lo=lo[0].cpu().numpy(), hi=hi[0].cpu().numpy(), names=np.array(names), physics_dt=pdt, decimation=sub)
    print(json.dumps(out, indent=2))
    print("[DIAG] wrote", path)
    env.close()


def analyse(Q, QD, alive, lo, hi, kind, sub, dt, pdt):
    steps = Q.shape[0] // sub
    Q, QD = Q[:, alive], QD[:, alive]  # (steps * sub, envs, joints)
    qk, qdk = Q[sub - 1 :: sub], QD[sub - 1 :: sub]  # the reward's samples: end of every control step
    lo_, hi_ = lo[alive][None], hi[alive][None]

    out = {"run": os.path.basename(os.path.dirname(os.path.abspath(args_cli.checkpoint))).split("_", 2)[-1],
           "checkpoint": os.path.abspath(args_cli.checkpoint), "task": args_cli.task, "envs": int(alive.sum()),
           "episode_s": steps * dt, "forms": {}}
    margin = torch.minimum(qk - lo_, hi_ - qk)[1:]
    for form in ("quad", "exp"):
        h, g = h_and_grad(form, qk, lo_, hi_)
        dq = qk[1:] - qk[:-1]
        dh = h[1:] - h[:-1]
        sampled = g[1:] * qdk[1:] * dt                 # h_dot_k dt, the reward's term (steps 2..T)
        alias = sampled - dh
        vel_term = g[1:] * (qdk[1:] * dt - dq)
        curv_term = g[1:] * dq - dh
        # the same sum at the physics rate vs. the exact change of h over the episode
        hs, _ = h_and_grad(form, Q, lo_, hi_)
        _, g_mid = h_and_grad(form, 0.5 * (Q[1:] + Q[:-1]), lo_, hi_)
        integ_200 = (g_mid * QD[1:] * pdt).sum(0)
        dh_total = hs[-1] - hs[0]
        per_env = lambda x: x.sum(0)  # (envs, joints): per-episode sums
        f = {}
        for name, x in (("sampled_hdot", sampled), ("delta_h", dh), ("alias", alias), ("velocity_sampling", vel_term),
                        ("curvature", curv_term)):
            pj = per_env(x).mean(0)  # mean over envs, per joint
            f[name] = {"total": float(pj.sum()), **{k: float(pj[[i for i, kk in enumerate(kind) if kk == k]].sum())
                                                  for k in ("hip", "thigh", "calf")}}
        f["alias_200Hz"] = float((integ_200 - dh_total).sum(1).mean())
        f["alias_by_margin"] = {}
        for a, b in zip(MARGIN_BINS[:-1], MARGIN_BINS[1:]):
            m = (margin >= a) & (margin < b)
            f["alias_by_margin"][f"[{a}, {b})"] = {"alias": float((alias * m).sum((0, 2)).mean()),
                                                   "frac_samples": float(m.float().mean())}
        out["forms"][form] = f
    # within-step velocity profile, toward the (quad) midpoint, weighted by |h'_quad|: E[h'(q_k) q_dot(s)] for the
    # 4 physics steps of control step k (s = 4 is the reward's sample) and E[h'(q_k) dq_k / dt] (the step's mean)
    _, g = h_and_grad("quad", qk, lo_, hi_)
    prof = {}
    for k in ("hip", "thigh", "calf"):
        idx = [i for i, kk in enumerate(kind) if kk == k]
        gk = g[1:, :, idx]
        prof[k] = {f"substep_{s + 1}": float((gk * QD[sub + s :: sub][: len(gk), :, idx]).mean()) for s in range(sub)}
        prof[k]["step_mean_velocity"] = float((gk * (qk[1:, :, idx] - qk[:-1, :, idx]) / dt).mean())
    out["quad_weighted_velocity_profile"] = prof
    # time at the hard limit (within 0.01 rad) per joint type, 200 Hz samples
    at_lim = (torch.minimum(Q - lo_, hi_ - Q) < 0.01).float().mean((0, 1))
    out["frac_physics_steps_within_0.01rad_of_limit"] = {k: float(at_lim[[i for i, kk in enumerate(kind) if kk == k]].mean())
                                                        for k in ("hip", "thigh", "calf")}
    out["frac_control_steps_within_0.2rad_of_limit_any_joint"] = float((margin < 0.2).any(-1).float().mean())
    # how PhysX's joint velocity relates to the position change over a physics step
    dev = ((Q[1:] - Q[:-1]) / pdt - QD[1:]).abs()
    out["physx_dq_vs_qdot_end"] = {"median_abs_dev": float(dev.median()), "frac_dev_over_1rad_s": float((dev > 1.0).float().mean())}
    return out


if __name__ == "__main__":
    main()
    app.close()
