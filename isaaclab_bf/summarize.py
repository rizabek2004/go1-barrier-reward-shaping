"""Final-policy metrics table: mean +- std over seeds per arm (arms.py) for every evaluation condition found in
results/eval/*.json, plus the command-sweep tracking (results/sweep/*.json). Writes results/eval_metrics.csv and
results/eval_metrics.md."""

import csv
import glob
import json
import os
import re

import numpy as np

from arms import ARMS, CONDITIONS, REF, RUN_RE

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("BF_RESULTS", os.path.join(HERE, "results"))
KEYS = ["vanilla_return", "barrier_return", "barrier_h_return", "barrier_hdot_return", "hdot_alias", "episode_length_s",
        "energy", "power", "smoothness", "max_action", "vel_err_sq", "yaw_err_sq", "pitch_reward", "pitch_err_sq",
        "height_err_sq", "near_limit_frac", "tilt_sq", "base_height", "ret_track_lin_vel_xy_exp",
        "ret_track_ang_vel_z_exp", "ret_dof_torques_l2", "raw_max_action", "raw_smoothness", "stance_foot_speed",
        "foot_air_frac", "step_air_time", "touchdown_rate"]


def load_eval():
    data = {}  # (arm, condition) -> key -> list over seeds
    for f in sorted(glob.glob(os.path.join(RES, "eval", "*_dr-*.json"))):
        m = re.match(rf"{RUN_RE}_dr-(on|off)(_lag4)?\.json", os.path.basename(f))
        if not m:
            continue
        d = json.load(open(f))
        cond = m.group(3) + (m.group(4) or "")
        for k in KEYS:
            if k in d:
                data.setdefault((m.group(1), cond), {}).setdefault(k, []).append(d[k])
    return data


def load_sweep(suffix=""):
    data = {}  # arm -> cmd -> list of achieved (vx, vy, wz) over seeds
    for f in sorted(glob.glob(os.path.join(RES, "sweep", "*.json"))):
        m = re.match(rf"{RUN_RE}{suffix}\.json", os.path.basename(f))
        if not m:
            continue
        for row in json.load(open(f)):
            data.setdefault(m.group(1), {}).setdefault(tuple(row["cmd"]), []).append(row["achieved_mean"])
    return data


def fmt(v):
    if len(v) == 1:  # one seed: no spread to show
        return f"{v[0]:.4g}"
    return f"{np.mean(v):.4g} ± {np.std(v):.2g}" if v else ""


def main():
    ev = load_eval()
    arms = [a for a in ARMS if any(k[0] == a for k in ev)]
    others = [a for a in arms if a != REF]
    conds = [c for c in CONDITIONS if any(k[1] == c for k in ev)]
    rows = []
    for cond in conds:
        for k in KEYS:
            if not any(k in ev.get((arm, cond), {}) for arm in arms):
                continue
            row = {"condition": cond, "metric": k}
            for arm in arms:
                v = ev.get((arm, cond), {}).get(k, [])
                row[f"{arm}_mean"] = float(np.mean(v)) if v else ""
                row[f"{arm}_std"] = float(np.std(v)) if v else ""
                row[f"{arm}_n"] = len(v)
            for arm in others:
                ok = row.get(f"{REF}_mean") not in ("", 0.0, None) and row[f"{arm}_mean"] != ""
                row[f"{arm}_over_vanilla"] = row[f"{arm}_mean"] / row[f"{REF}_mean"] if ok else ""
            rows.append(row)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "eval_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    head = "| metric | " + " | ".join(ARMS[a]["label"] for a in arms) + " | " + \
        " | ".join(f"{ARMS[a]['label']} / {ARMS[REF]['label']}" for a in others) + " |"
    lines = ["# Final-policy evaluation (mean ± std over seeds, or the value for a single seed; 1024 envs, one 20 s "
             "episode each)", ""]
    for cond in conds:
        lines += [f"## {CONDITIONS[cond]}", "", head, "|---" * (1 + len(arms) + len(others)) + "|"]
        for r in rows:
            if r["condition"] != cond:
                continue
            cells = [fmt(ev.get((a, cond), {}).get(r["metric"], [])) for a in arms]
            ratios = [f"{r[f'{a}_over_vanilla']:.3f}" if r[f"{a}_over_vanilla"] != "" else "" for a in others]
            lines.append(f"| {r['metric']} | " + " | ".join(cells + ratios) + " |")
        lines.append("")
    for lag_name, sw in {"no lag": load_sweep(), "random 0-20 ms lag (unseen in training)": load_sweep("_lag4")}.items():
        if not sw:
            continue
        lines += [f"## Command sweep, {lag_name} (nominal physics, achieved velocity averaged over t ∈ [2, 6] s, "
                  "16 envs × seeds)", "", "| command (vx, vy, wz) | " + " | ".join(f"{ARMS[a]['label']} achieved" for a in arms) + " |",
                  "|---" * (1 + len(arms)) + "|"]
        for cmd in sw.get(arms[0], {}):
            cells = []
            for arm in arms:
                a = np.array(sw.get(arm, {}).get(cmd, [[np.nan] * 3]))
                cells.append(", ".join(f"{x:+.2f}" for x in a.mean(0)))
            lines.append(f"| {', '.join(f'{c:+.1f}' for c in cmd)} | " + " | ".join(cells) + " |")
        lines.append("")
    open(os.path.join(RES, "eval_metrics.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
