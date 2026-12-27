"""Convergence speed (training curves) and posture / joint-limit margins (video trajectories), per run.

Convergence: env steps (millions) until the EMA-smoothed training curve (0.9, as in plot_fig8) first reaches
  - 90% of the vanilla arm's (arms.REF) final vanilla-reward return (mean over its seeds of the last 50 logged iterations)
  - velocity error^2 <= 0.15
  - angle-tracking (pitch) reward >= 0.75 (batches with a pitch command)
  - yaw-rate error^2 <= 0.15
Posture, from results/video/<run>_traj.npz (nominal physics, rollout.py's fixed command script):
  - mean |hip|, thigh and calf angle over the 4 legs while walking forward at 1 m/s (t in [2, 5) s)
  - mean base height and the calf's smallest margin to its lower limit in the crouch segment (height command 0.22 m
    while walking at 0.5 m/s from t = 13 s), over t in [14, 16) s, i.e. after the robot has settled; without a height
    command (batch 5) the same columns over the same window, which is then a plain 0.5 m/s walk
  - smallest margin of any joint to its limit over the whole 20 s run
h_dot sampling surplus, from results/hdot_diag/<run>.json (diag_hdot.py), scored with both barrier forms.
Energy by joint type, from results/power_diag/<run>.json (diag_power.py).
25 Hz chatter (the Nyquist frequency of the 50 Hz control), per joint type:
  - actions (video run, whole 20 s): share of the action variance at 20-25 Hz and how often consecutive action
    changes reverse sign (a pure 25 Hz alternation gives 1.0)
  - joint motion (diag_hdot.py's 200 Hz trace of env 0): share of the q_dot power at 20-30 Hz
Usage: python analyze.py [--logs logs/rsl_rl/bf_go1] [--results results] [--out results/analysis.md]
"""

import argparse
import glob
import json
import os
import re

import numpy as np

from arms import ARMS, HDOT_RETURN_PER_SUM, REF, RUN_RE
from plot_fig8 import ema, load_runs

HERE = os.path.dirname(os.path.abspath(__file__))
# Go1 joint limits from the robot description (= Isaac Lab's joint_pos_limits), per joint type
LIMITS = {"hip": (-0.863, 0.863), "thigh": (-0.686, 4.501), "calf": (-2.818, -0.888)}
THRESHOLDS = [("vanilla_return", "90% of vanilla's final return", None), ("vel_err_sq", "velocity error² ≤ 0.15", 0.15),
              ("pitch_reward", "pitch reward ≥ 0.75", 0.75), ("yaw_err_sq", "yaw-rate error² ≤ 0.15", 0.15)]
BELOW = ("vel_err_sq", "yaw_err_sq")  # thresholds reached from above


def first_crossing(x, y, thr, below):
    hit = np.nonzero(y <= thr if below else y >= thr)[0]
    return x[hit[0]] / 1e6 if len(hit) else None


def convergence(runs):
    ref = [s["vanilla_return"][1][-50:].mean() for s in runs.get(REF, {}).values() if "vanilla_return" in s]
    target = 0.9 * float(np.mean(ref)) if ref else None
    lines = ["## Convergence (M env steps until the smoothed training curve reaches the threshold; seeds in order)", "",
             f"Final vanilla return of the vanilla arm (last 50 iterations, mean over seeds): "
             f"{target / 0.9:.2f}" if target else "No vanilla runs: the return threshold is skipped.", "",
             "| threshold | " + " | ".join(runs) + " |", "|---" * (1 + len(runs)) + "|"]
    for key, name, thr in THRESHOLDS:
        if key == "vanilla_return":
            if target is None:
                continue
            thr = target
        if not any(key in s for seeds in runs.values() for s in seeds.values()):
            continue
        cells = []
        for arm, seeds in runs.items():
            vals = []
            for seed in sorted(seeds):
                if key not in seeds[seed]:
                    vals.append("–")
                    continue
                x, y = seeds[seed][key]
                c = first_crossing(x, ema(y, 0.9), thr, below=(key in BELOW))
                vals.append(f"{c:.0f}" if c is not None else "never")
            cells.append(" / ".join(vals))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def posture(results):
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "video", "*_traj.npz"))):
        run = os.path.basename(f)[: -len("_traj.npz")]
        tr = dict(np.load(f))
        t, q, z = tr["t"], tr["joint_pos_sdk"], tr["root_pos"][:, 2]
        names = [str(n) for n in tr["joint_names_sdk"]]
        kind = [n.split("_")[1] for n in names]  # hip / thigh / calf
        lo = np.array([LIMITS[k][0] for k in kind])
        hi = np.array([LIMITS[k][1] for k in kind])
        margin = np.minimum(q - lo, hi - q)
        walk = (t >= 2.0) & (t < 5.0)
        crouch = (t >= 14.0) & (t < 16.0)
        has_height = "script" in tr and not np.isnan(tr["script"][:, 5].astype(float)).all()
        idx = {k: [i for i, kk in enumerate(kind) if kk == k] for k in LIMITS}
        worst = margin.min(axis=0)
        j = int(np.argmin(worst))
        rows.append({
            "run": run,
            "hip": np.abs(q[walk][:, idx["hip"]]).mean(), "thigh": q[walk][:, idx["thigh"]].mean(),
            "calf": q[walk][:, idx["calf"]].mean(), "z_walk": z[walk].mean(),
            "z_crouch": z[crouch].mean(), "calf_margin_crouch": (q[crouch][:, idx["calf"]] - LIMITS["calf"][0]).min(),
            "min_margin": worst[j], "min_joint": names[j], "falls": int(tr["falls"]), "has_height": has_height,
        })
    if all(r["has_height"] for r in rows):
        seg = "crouch cmd 0.22 m"
    elif not any(r["has_height"] for r in rows):
        seg = "walk 0.5 m/s (t = 14-16 s)"
    else:
        seg = "t = 14-16 s (0.5 m/s; crouch cmd 0.22 m where commanded)"
    lines = ["## Posture and joint-limit margins (video run, nominal physics)", "",
             f"| run | walk 1 m/s: mean abs hip / thigh / calf (rad) | walk: base height (m) | {seg}: base height (m) | "
             f"{seg}: calf margin to −2.818 (rad) | smallest margin of any joint (rad) | falls |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['hip']:.2f} / {r['thigh']:.2f} / {r['calf']:.2f} | {r['z_walk']:.3f} | "
                     f"{r['z_crouch']:.3f} | {r['calf_margin_crouch']:.2f} | {r['min_margin']:.2f} ({r['min_joint']}) | {r['falls']} |")
    return lines


def gait_table(results):
    """Feet during the 1 m/s forward walk (t in [2, 5) s) of the video run: a foot is in the air when its origin is more
    than 2 cm above its own ground level (5th percentile of its height over the run)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "video", "*_traj.npz"))):
        tr = dict(np.load(f))
        t, feet = tr["t"], tr["feet_pos"]
        w = (t >= 2.0) & (t < 5.0)
        lift = feet[w][:, :, 2] - np.percentile(feet[:, :, 2], 5, axis=0)
        air = lift > 0.02
        speed = np.linalg.norm(np.diff(feet[w][:, :, :2], axis=0), axis=-1) / float(tr["dt"])
        stance = ~air[1:]
        rows.append((os.path.basename(f)[: -len("_traj.npz")], air.mean(), lift.max(0).mean() * 100,
                     (np.diff(air.astype(int), axis=0) == 1).sum(0).mean() / 3.0,
                     (speed * stance).sum() / max(stance.sum(), 1), (~air).all(1).mean()))
    if not rows:
        return []
    lines = ["## Gait during the 1 m/s walk (video run, t = 2-5 s; per foot, averaged over the 4 feet)", "",
             "| run | feet in the air | max foot lift (cm) | liftoffs per s per foot | stance-foot speed (m/s) | all 4 feet on the ground |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]:.2f} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.2f} | {r[5]:.2f} |")
    return lines


def hdot_tables(results):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(results, "hdot_diag", "*.json")))]
    rows = [r for r in rows if re.fullmatch(RUN_RE, r["run"])]
    if not rows:
        return []
    rows.sort(key=lambda r: (list(ARMS).index(r["run"].split("_")[0]), r["run"]))
    lines = ["## h_dot sampling surplus (diag_hdot.py: one 20 s episode, 512 envs, nominal physics, training commands)", "",
             "Per episode: the reward's h_dot part sum_k h'(q_k) q_dot_k dt, the change of h it would equal if the samples "
             "represented the motion, and the difference (surplus). Surplus = velocity sampling h'(q_k) (q_dot_k dt − Δq_k) "
             "+ curvature (h'(q_k) Δq_k − Δh_k, = −A Δq_k² ≤ 0 for h_quad). Last column: the same sum over every physics "
             "step (200 Hz; h' at the step's midpoint × the step's end velocity, which is how PhysX advances q), i.e. "
             "the part of the surplus that is not the 50 Hz sampling (impacts, limit contacts; for h_exp also its "
             "steepness near the limits).", ""]
    if HDOT_RETURN_PER_SUM != 1.0:
        lines += [f"The reward of this batch pays {HDOT_RETURN_PER_SUM:g} × these sums as its h_dot return "
                  f"(barrier_hdot_return), so a surplus of x here is {HDOT_RETURN_PER_SUM:g}·x of reward.", ""]
    trained = {f: [a for a, st in ARMS.items() if st["barrier"] and st["form"] == f] for f in ("exp", "quad")}
    for form in sorted(("quad", "exp"), key=lambda f: not trained[f]):
        who = f"the barrier {' and '.join(trained[form])} trains on" if trained[form] else "no arm trains on it; for comparison"
        lines += [f"### Scored with h_{form} ({who})", "",
                  "| run | sum h_dot dt | h_T − h_1 | surplus | velocity sampling / curvature | surplus: hip / thigh / calf | "
                  "surplus from samples < 0.2 rad from a limit | surplus, 200 Hz sum |", "|---" * 8 + "|"]
        for r in rows:
            f = r["forms"][form]
            near = f["alias_by_margin"]["[0.0, 0.1)"]["alias"] + f["alias_by_margin"]["[0.1, 0.2)"]["alias"]
            lines.append(f"| {r['run']} | {f['sampled_hdot']['total']:.2f} | {f['delta_h']['total']:.2f} | "
                         f"{f['alias']['total']:.2f} | {f['velocity_sampling']['total']:.2f} / {f['curvature']['total']:.2f} | "
                         f"{f['alias']['hip']:.2f} / {f['alias']['thigh']:.2f} / {f['alias']['calf']:.2f} | {near:.2f} | "
                         f"{f['alias_200Hz']:.2f} |")
        lines.append("")
    lines += ["### Time near the joint limits (same episodes)", "",
              "| run | control steps with any joint < 0.2 rad from a limit | physics steps within 0.01 rad of a limit: hip / thigh / calf |",
              "|---|---|---|"]
    for r in rows:
        a = r["frac_physics_steps_within_0.01rad_of_limit"]
        lines.append(f"| {r['run']} | {r['frac_control_steps_within_0.2rad_of_limit_any_joint']:.3f} | "
                     f"{a['hip']:.4f} / {a['thigh']:.4f} / {a['calf']:.4f} |")
    return lines


def power_table(results):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(results, "power_diag", "*.json")))]
    rows = [r for r in rows if re.fullmatch(RUN_RE, r["run"])]
    if not rows:
        return []
    rows.sort(key=lambda r: (list(ARMS).index(r["run"].split("_")[0]), r["run"]))
    kinds = ("hip", "thigh", "calf")
    lines = ["## Energy by joint type (diag_power.py: one 20 s episode, 512 envs, nominal physics, training commands)", "",
             "Energy = sum |tau q_dot| dt at the physics rate (the eq. 13 metric), per episode, summed over the 4 joints "
             "of a type; |tau|, |q_dot| and q are time means per joint; 'at limit' = physics steps within 0.01 rad of a "
             "limit, where the joint-limit constraint and not the motor carries load.", "",
             "| run | energy (J): total | hip / thigh / calf | mean abs tau (N m): hip / thigh / calf | "
             "mean abs q_dot (rad/s): hip / thigh / calf | mean q: abs hip / thigh / calf (rad) | at limit: calf |",
             "|---" * 7 + "|"]
    for r in rows:
        b = r["by_kind"]
        lines.append(f"| {r['run']} | {r['energy_total']:.0f} | " + " / ".join(f"{b[k]['energy']:.0f}" for k in kinds) + " | "
                     + " / ".join(f"{b[k]['mean_abs_tau']:.1f}" for k in kinds) + " | "
                     + " / ".join(f"{b[k]['mean_abs_qdot']:.1f}" for k in kinds) + " | "
                     + f"{b['hip']['mean_abs_q']:.2f} / {b['thigh']['mean_q']:.2f} / {b['calf']['mean_q']:.2f} | "
                     + f"{b['calf']['frac_within_0.01rad_of_limit']:.3f} |")
    return lines


def band_share(x, fs, f_lo, f_hi, seg):
    """Share of the (per-segment de-meaned) power of each column of x (T, J) in [f_lo, f_hi] Hz; Hann-windowed
    periodograms averaged over non-overlapping segments of `seg` samples."""
    n = x.shape[0] // seg * seg
    xs = x[:n].reshape(-1, seg, x.shape[1])
    xs = xs - xs.mean(1, keepdims=True)
    power = (np.abs(np.fft.rfft(xs * np.hanning(seg)[None, :, None], axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    band = (f >= f_lo) & (f <= f_hi)
    return power[band].sum(0) / power[1:].sum(0)


def chatter_table(results):
    kinds = ("hip", "thigh", "calf")
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "video", "*_traj.npz"))):
        run = os.path.basename(f)[: -len("_traj.npz")]
        tr = np.load(f)
        a = tr["actions_sdk"].astype(np.float64)
        idx = {k: [i for i, n in enumerate(tr["joint_names_sdk"]) if str(n).split("_")[1] == k] for k in kinds}
        da = np.diff(a, axis=0)
        share = band_share(a, 1.0 / float(tr["dt"]), 20.0, 25.0, 100)
        flip = (da[1:] * da[:-1] < 0).mean(0)
        row = {"run": run, "a_share": [share[idx[k]].mean() for k in kinds], "flip": [flip[idx[k]].mean() for k in kinds],
               "da": [np.abs(da[:, idx[k]]).mean() for k in kinds], "qd_share": None}
        trace = os.path.join(results, "hdot_diag", f"{run}_trace.npz")
        if os.path.exists(trace):
            d = np.load(trace)
            qs = band_share(d["qd"].astype(np.float64), 1.0 / float(d["physics_dt"]), 20.0, 30.0, 400)
            row["qd_share"] = [qs[[i for i, n in enumerate(d["names"]) if str(n).split("_")[1] == k]].mean() for k in kinds]
        rows.append(row)
    if not rows:
        return []
    rows.sort(key=lambda r: (list(ARMS).index(r["run"].split("_")[0]) if r["run"].split("_")[0] in ARMS else 99, r["run"]))
    lines = ["## 25 Hz chatter (the Nyquist frequency of the 50 Hz control)", "",
             "Actions: video run (nominal physics, fixed command script), whole 20 s. Joint motion: diag_hdot.py's 200 Hz "
             "trace of env 0 (one 20 s episode, training commands). Values per joint type: hip / thigh / calf.", "",
             "| run | action variance at 20–25 Hz | consecutive Δa reversing sign | mean abs Δa | q_dot power at 20–30 Hz (200 Hz trace) |",
             "|---|---|---|---|---|"]
    fmt = lambda v, p: " / ".join(f"{x:.{p}f}" for x in v)  # noqa: E731
    for r in rows:
        lines.append(f"| {r['run']} | {fmt(r['a_share'], 2)} | {fmt(r['flip'], 2)} | {fmt(r['da'], 2)} | "
                     f"{fmt(r['qd_share'], 2) if r['qd_share'] else '–'} |")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default=os.path.join(HERE, "logs", "rsl_rl", "bf_go1"))
    p.add_argument("--results", default=os.environ.get("BF_RESULTS", os.path.join(HERE, "results")))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    runs = {arm: seeds for arm, seeds in load_runs(a.logs).items() if arm in ARMS}  # the batch's arms (arms.py) only
    runs = dict(sorted(runs.items(), key=lambda kv: (kv[0] != REF, kv[0])))  # vanilla first
    lines = ["# Batch analysis", "", f"Training logs: `{os.path.relpath(a.logs, HERE)}`", ""]
    lines += convergence(runs) + [""] + posture(a.results) + [""] + gait_table(a.results) + [""] + hdot_tables(a.results) + [""]
    lines += power_table(a.results) + [""] + chatter_table(a.results) + [""]
    out = a.out or os.path.join(a.results, "analysis.md")
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
