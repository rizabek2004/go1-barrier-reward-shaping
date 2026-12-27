"""Evaluate, export or record a trained BF-Go1 policy.

  --mode eval    N envs, one full episode length, domain randomization as in training ("--dr on") or nominal
                 ("--dr off"); writes results/eval/<run>_<dr>.json with the episode metrics of MetricsWrapper.
  --mode export  writes results/deploy/<run>/{policy.pt, policy.onnx, deploy_config.yaml} and checks that both
                 exported files reproduce the training policy's actions on a recorded batch of observations.
  --mode record  1 env, nominal physics, a fixed command script (SCRIPT, or SCRIPT_VEL for the tasks without pitch and
                 height commands); writes the simulated trajectory
                 (base pose, joint angles, feet, commands, measured velocities) to results/video/<run>_traj.npz.
                 No camera: Isaac Sim 5.1's RTX renderer segfaults on NVIDIA driver 595.x, so render_mujoco.py
                 draws the recorded Isaac Lab trajectory with MuJoCo's renderer instead.
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--mode", choices=["eval", "export", "record", "sweep"], required=True)
parser.add_argument("--dr", choices=["on", "off"], default="on")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--lag_max", type=int, default=None, help="test-time actuation lag ~ U{0..lag_max} physics steps (5 ms); default: the task's own lag")
parser.add_argument("--out_dir", default=None, help="eval / record: output folder (default results/eval, results/video)")
parser.add_argument("--tag", default="", help="eval / record: suffix of the output name (e.g. it1500 for an intermediate checkpoint)")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
sys.argv = [sys.argv[0]]
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bf_go1  # noqa: F401, E402
from bf_go1.metrics_wrapper import MetricsWrapper  # noqa: E402

RESULTS = os.environ.get("BF_RESULTS", os.path.join(HERE, "results"))
# Unitree SDK motor order (go1 legged_sdk): FR, FL, RR, RL x (hip, thigh, calf)
SDK_ORDER = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
# fixed command script for the video: (t_start, vx, vy, yaw_rate, pitch, height)
SCRIPT = [
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.30),
    (1.0, 1.0, 0.0, 0.0, 0.0, 0.30),
    (5.0, 0.6, 0.0, 0.8, 0.0, 0.30),
    (9.0, 0.0, 0.0, 0.0, 0.3, 0.30),
    (11.0, 0.0, 0.0, 0.0, -0.3, 0.30),
    (13.0, 0.5, 0.0, 0.0, 0.0, 0.22),
    (16.0, -0.5, 0.0, 0.0, 0.0, 0.30),
    (19.0, 0.0, 0.0, 0.0, 0.0, 0.30),
]
# the same script for the velocity-only tasks (batch 5: no pitch / height command): the pitch segments become sideways
# walking and the crouch a slow forward walk; NaN = not commanded
NAN = float("nan")
SCRIPT_VEL = [
    (0.0, 0.0, 0.0, 0.0, NAN, NAN),
    (1.0, 1.0, 0.0, 0.0, NAN, NAN),
    (5.0, 0.6, 0.0, 0.8, NAN, NAN),
    (9.0, 0.0, 0.5, 0.0, NAN, NAN),
    (11.0, 0.0, -0.5, 0.0, NAN, NAN),
    (13.0, 0.5, 0.0, 0.0, NAN, NAN),
    (16.0, -0.5, 0.0, 0.0, NAN, NAN),
    (19.0, 0.0, 0.0, 0.0, NAN, NAN),
]
VIDEO_S = 20.0
# command sweep: (vx, vy, yaw_rate), each held fixed for 16 envs
SWEEP = [(1.0, 0, 0), (0.5, 0, 0), (0.0, 0, 0), (-0.5, 0, 0), (-1.0, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0, 0, 1.0), (0, 0, -1.0)]
FRAME_EVERY_S = 0.4


def run_name():
    return os.path.basename(os.path.dirname(os.path.abspath(args_cli.checkpoint))).split("_", 2)[-1]


def make_env():
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg.seed = args_cli.seed
    for c in bf_go1.apply_run_reward_params(cfg, args_cli.checkpoint):  # the barrier the run trained with
        print("[ROLLOUT] reward parameter from the run:", c)
    if args_cli.mode == "sweep":
        cfg.scene.num_envs = len(SWEEP) * 16
    if args_cli.mode in ("record", "sweep"):
        if args_cli.mode == "record":
            cfg.scene.num_envs = 1
        cfg.episode_length_s = VIDEO_S + 1.0
        cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        vc = cfg.commands.base_velocity
        vc.heading_command = False
        vc.rel_standing_envs = 0.0
        vc.rel_heading_envs = 0.0
        vc.resampling_time_range = (1e9, 1e9)
        for name in ("body_pitch", "body_height"):
            if getattr(cfg.commands, name, None) is not None:
                getattr(cfg.commands, name).resampling_time_range = (1e9, 1e9)
    if args_cli.dr == "off" or args_cli.mode in ("record", "sweep"):
        bf_go1.set_nominal(cfg)
    if args_cli.lag_max is not None:  # otherwise the task's own lag (sim-to-real tasks: walk-these-ways' fixed 30 ms)
        cfg.actions.joint_pos.lag_physics_steps_range = (0, args_cli.lag_max)
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    env = MetricsWrapper(env)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(args_cli.checkpoint)
    return env, runner


def do_eval(env, runner):
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    # start every env at the beginning of an episode
    obs, _ = env.reset()
    steps = int(u.max_episode_length) + 5
    sums, count = {}, 0
    # raw policy output (before the +-10 clip that MetricsWrapper's smoothness / max_action see), per episode
    n_env, dev = u.num_envs, u.device
    raw_max, raw_d, raw_n = torch.zeros(n_env, device=dev), torch.zeros(n_env, device=dev), torch.zeros(n_env, device=dev)
    prev = torch.zeros(n_env, u.action_manager.total_action_dim, device=dev)
    raw_tot = {"raw_max_action": 0.0, "raw_smoothness": 0.0}
    for _ in range(steps):
        first = u.episode_length_buf == 0
        with torch.inference_mode():
            act = policy(obs)
            obs, _, dones, extras = env.step(act)
        raw_max = torch.maximum(raw_max, act.abs().max(dim=1).values)
        d = torch.linalg.norm(act - prev, dim=1)
        raw_d += torch.where(first, torch.zeros_like(d), d)
        raw_n += (~first).float()
        prev = act.clone()
        n = int(dones.sum().item())
        if n == 0:
            continue
        ids = dones.bool()
        raw_tot["raw_max_action"] += float(raw_max[ids].sum())
        raw_tot["raw_smoothness"] += float((-raw_d[ids] / raw_n[ids].clamp(min=1)).sum())
        raw_max[ids], raw_d[ids], raw_n[ids], prev[ids] = 0.0, 0.0, 0.0, 0.0
        log = extras.get("log", {})
        for k, v in log.items():
            if k.startswith("BF/"):
                sums[k] = sums.get(k, 0.0) + float(v) * n
        count += n
    out = {k[3:]: v / count for k, v in sums.items()}
    out.update({k: v / count for k, v in raw_tot.items()})
    out["episodes"] = count
    out_dir = args_cli.out_dir or os.path.join(RESULTS, "eval")
    os.makedirs(out_dir, exist_ok=True)
    lag = f"_lag{args_cli.lag_max}" if args_cli.lag_max else ""
    tag = f"_{args_cli.tag}" if args_cli.tag else ""
    path = os.path.join(out_dir, f"{run_name()}{tag}_dr-{args_cli.dr}{lag}.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"[EVAL] {path}\n{json.dumps(out, indent=2)}")


def do_export(env, runner):
    u = env.unwrapped
    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    out_dir = os.path.join(RESULTS, "deploy", run_name())
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=out_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=out_dir, filename="policy.onnx")

    # recorded observations from a short rollout
    policy = runner.get_inference_policy(device=u.device)
    obs, _ = env.reset()
    batch = []
    for _ in range(50):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        batch.append(obs["policy"].clone())
    x = torch.cat(batch)[:4096]
    with torch.inference_mode():
        ref = policy_nn.act_inference({"policy": x}).cpu()
    jit = torch.jit.load(os.path.join(out_dir, "policy.pt"), map_location="cpu")
    with torch.inference_mode():
        y_jit = jit(x.cpu())
    import onnxruntime as ort

    sess = ort.InferenceSession(os.path.join(out_dir, "policy.onnx"))
    # the exported onnx graph has a fixed batch size of 1 (one robot), so check it row by row
    name = sess.get_inputs()[0].name
    x_np = x.cpu().numpy()
    y_onnx = torch.from_numpy(np.concatenate([sess.run(None, {name: x_np[i : i + 1]})[0] for i in range(512)]))
    err_jit = (y_jit - ref).abs().max().item()
    err_onnx = (y_onnx - ref[:512]).abs().max().item()
    # GPU (training) vs CPU (export) float32 matmuls differ by rounding that grows with the output size, so the check is
    # relative to the largest action in the batch
    scale = max(1.0, ref.abs().max().item())
    print(f"[EXPORT] max |jit - policy| = {err_jit:.2e}, max |onnx - policy| = {err_onnx:.2e}, max |action| = {scale:.2f}")

    robot = u.scene["robot"]
    names = list(robot.joint_names)
    om = u.observation_manager
    terms = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    hist = om.cfg.policy.history_length
    layout, start = [], 0
    for t, d in zip(terms, dims):
        n = int(np.prod(d))
        layout.append({"term": t, "start": start, "size": n, "per_frame": n // hist})
        start += n
    act_cfg = u.cfg.actions.joint_pos
    cfg = {
        "policy_input_dim": int(x.shape[1]),
        "policy_output_dim": int(ref.shape[1]),
        "control_hz": round(1.0 / u.step_dt),
        "joint_names_isaaclab_order": names,
        "sdk_order": SDK_ORDER,
        "isaaclab_to_sdk": [names.index(n) for n in SDK_ORDER],
        "sdk_to_isaaclab": [SDK_ORDER.index(n) for n in names],
        "index_map_usage": "gathers: q_sdk = q_isaaclab[isaaclab_to_sdk]; q_isaaclab = q_sdk[sdk_to_isaaclab]",
        "observation_scaling": "none: every term is fed raw (no scale, no clip); noise is training-only",
        "default_joint_pos_isaaclab_order": robot.data.default_joint_pos[0].cpu().tolist(),
        "action": {
            "formula": "q_target = default_joint_pos + action_scale * clip(action, -clip, clip)",
            "action_scale": float(act_cfg.scale),
            "clip": float(load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point").clip_actions),
        },
        "latency": (f"trained with a fixed {act_cfg.lag_physics_steps_range[0] * 5} ms lag on the joint targets (walk-these-ways)"
                    if act_cfg.lag_physics_steps_range[0] > 0 else
                    "trained without actuation lag; tested in sim with a random 0-20 ms lag (results/sweep/*_lag4.json)"),
        "pd_gains_hardware": {"kp": 20.0, "kd": 0.5, "note": "gains the Go1 actuator net was fitted with (walk-these-ways)"},
        "observation": {
            "history_length": hist,
            "history_order": "per term: oldest frame first, newest last; terms concatenated in the order below",
            "terms": layout,
            "joint_pos": "q - default_joint_pos (isaaclab order)",
            "joint_vel": "qdot (isaaclab order)",
            "base_ang_vel": "IMU gyro, base frame, rad/s",
            "projected_gravity": "gravity unit vector in base frame",
            "actions": "previous raw policy output (after clip)",
            "pitch_command": "rad, positive = nose up",
            "height_command": "m, base height target",
        },
        **({"gait_clock": {
            "formula": ("gait_index += frequency / control_hz each control step (from 0 at start); x_i = (gait_index + "
                        "offset_i) mod 1; warped_i = x_i * 0.5 / duration if x_i < duration else 0.5 + (x_i - duration) * "
                        "0.5 / (1 - duration); clock_i = sin(2 pi warped_i), feet ordered FL, FR, RL, RR"),
            "frequency_hz": float(u.cfg.gait_frequency), "duration": float(u.cfg.gait_duration),
            "offsets_FL_FR_RL_RR": [float(v) for v in u.gait.offsets.tolist()],
        }} if hasattr(u, "gait") else {}),
        "command_ranges": {
            "lin_vel_x": list(u.cfg.commands.base_velocity.ranges.lin_vel_x),
            "lin_vel_y": list(u.cfg.commands.base_velocity.ranges.lin_vel_y),
            "ang_vel_z": list(u.cfg.commands.base_velocity.ranges.ang_vel_z),
            "body_pitch": list(u.cfg.commands.body_pitch.range),
            "body_height": list(u.cfg.commands.body_height.range),
        },
        "export_check": {"max_abs_err_jit": err_jit, "max_abs_err_onnx": err_onnx, "num_samples_jit": int(x.shape[0]), "num_samples_onnx": 512,
                         "max_abs_action": scale, "check": "max_abs_err / max(1, max_abs_action) < 1e-5"},
        "checkpoint": os.path.abspath(args_cli.checkpoint),
    }
    with open(os.path.join(out_dir, "deploy_config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    assert max(err_jit, err_onnx) / scale < 1e-5, "exported policy does not match"
    print(f"[EXPORT] wrote {out_dir}")


def do_record(env, runner):
    u = env.unwrapped
    policy = runner.get_inference_policy(device=u.device)
    robot = u.scene["robot"]
    vel = u.command_manager.get_term("base_velocity")
    cmds = u.command_manager.active_terms
    pitch = u.command_manager.get_term("body_pitch") if "body_pitch" in cmds else None
    height = u.command_manager.get_term("body_height") if "body_height" in cmds else None
    script = SCRIPT if pitch is not None else SCRIPT_VEL
    feet = [robot.body_names.index(f"{leg}_foot") for leg in ("FR", "FL", "RR", "RL")]
    sdk = [robot.joint_names.index(n) for n in SDK_ORDER]
    obs, _ = env.reset()
    n_steps = int(VIDEO_S / u.step_dt)
    log = {k: [] for k in ("t", "root_pos", "root_quat", "joint_pos_sdk", "feet_pos", "cmd", "lin_vel_b", "ang_vel_b",
                           "projected_gravity", "terminated", "actions_sdk")}
    for i in range(n_steps):
        t = i * u.step_dt
        seg = [s for s in script if s[0] <= t][-1]
        vel.vel_command_b[:] = torch.tensor(seg[1:4], device=u.device)
        if pitch is not None:
            pitch.command[:, 0] = seg[4]
        if height is not None:
            height.command[:, 0] = seg[5]
        # the policy sees the new command from the next step on (one 20 ms step late)
        with torch.inference_mode():
            act = policy(obs)
            obs, _, dones, _ = env.step(act)
        d = robot.data
        log["actions_sdk"].append(act[0, sdk])  # raw policy output (Fig. 10), before the clip and the 0.25 scale
        log["t"].append(t + u.step_dt)
        log["root_pos"].append(d.root_pos_w[0] - u.scene.env_origins[0])
        log["root_quat"].append(d.root_quat_w[0])  # w, x, y, z (same convention as MuJoCo)
        log["joint_pos_sdk"].append(d.joint_pos[0, sdk])
        log["feet_pos"].append(d.body_pos_w[0, feet] - u.scene.env_origins[0])
        log["cmd"].append(torch.tensor(seg[1:], device=u.device))
        log["lin_vel_b"].append(d.root_lin_vel_b[0])
        log["ang_vel_b"].append(d.root_ang_vel_b[0])
        log["projected_gravity"].append(d.projected_gravity_b[0])
        log["terminated"].append(u.termination_manager.terminated[0:1].float())
    out = {k: torch.stack([torch.as_tensor(x, device=u.device) for x in v]).cpu().numpy() for k, v in log.items()}
    falls = int(out["terminated"].sum())
    out_dir = args_cli.out_dir or os.path.join(RESULTS, "video")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"_{args_cli.tag}" if args_cli.tag else ""
    path = os.path.join(out_dir, f"{run_name()}{tag}_traj.npz")
    np.savez_compressed(path, **out, falls=falls, dt=u.step_dt, joint_names_sdk=np.array(SDK_ORDER),
                        script=np.array(script), checkpoint=os.path.abspath(args_cli.checkpoint))
    print(f"[RECORD] {path}  steps={n_steps} falls={falls}")


def do_sweep(env, runner):
    """Achieved base velocity under fixed commands (nominal physics), averaged over t in [2, 6] s."""
    u = env.unwrapped
    policy = runner.get_inference_policy(device=u.device)
    robot = u.scene["robot"]
    vel = u.command_manager.get_term("base_velocity")
    cmd = torch.tensor(SWEEP, device=u.device, dtype=torch.float).repeat_interleave(16, 0)
    obs, _ = env.reset()
    v_sum, n, falls = torch.zeros(len(cmd), 3, device=u.device), 0, torch.zeros(len(cmd), device=u.device)
    for i in range(int(6.0 / u.step_dt)):
        vel.vel_command_b[:] = cmd
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        falls += u.termination_manager.terminated.float()
        if i * u.step_dt >= 2.0:
            d = robot.data
            v_sum += torch.stack([d.root_lin_vel_b[:, 0], d.root_lin_vel_b[:, 1], d.root_ang_vel_b[:, 2]], 1)
            n += 1
    v = (v_sum / n).view(len(SWEEP), 16, 3)
    rows = []
    for k, c in enumerate(SWEEP):
        m, sd = v[k].mean(0).tolist(), v[k].std(0).tolist()
        rows.append({"cmd": list(c), "achieved_mean": m, "achieved_std": sd, "falls": int(falls.view(len(SWEEP), 16)[k].sum())})
        print(f"[SWEEP] cmd {c}  ->  vx {m[0]:+.2f}  vy {m[1]:+.2f}  wz {m[2]:+.2f}   falls {rows[-1]['falls']}")
    os.makedirs(os.path.join(RESULTS, "sweep"), exist_ok=True)
    lag = f"_lag{args_cli.lag_max}" if args_cli.lag_max else ""
    json.dump(rows, open(os.path.join(RESULTS, "sweep", f"{run_name()}{lag}.json"), "w"), indent=2)


def main():
    env, runner = make_env()
    {"eval": do_eval, "export": do_export, "record": do_record, "sweep": do_sweep}[args_cli.mode](env, runner)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
