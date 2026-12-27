"""Fig. 10 of the paper: raw policy actions of the two front shoulder-flexion (thigh) joints over 2 s of the
velocity-tracking task, one panel per arm of arms.py (the vanilla arm first).

Uses the recorded trajectories (results/video/<run>_traj.npz, nominal physics, fixed command script; the window is
inside the 1 m/s forward-walk segment). Picks the same run per arm as make_video.py unless --vanilla / --barrier are
given. Also writes per-seed action statistics over the window to results/fig10_action_stats.md.
Usage: python plot_fig10.py [--t0 2.0] [--vanilla vanilla_s2 --bfexp bfexp_s1 --bfquad bfquad_s3]
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from arms import ARMS, EVAL_TAG, REF  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("BF_RESULTS", os.path.join(HERE, "results"))
JOINTS = {"FL_thigh_joint": ("left shoulder", "#2a78d6", "-"), "FR_thigh_joint": ("right shoulder", "#eb6834", "--")}
TITLES = {"vanilla": "Action Values (Vanilla Policy)", "barrier": "Action Values (Barrier Policy)",
          "bfexp": "Action Values (Barrier Policy, exp)", "bfquad": "Action Values (Barrier Policy, quad)",
          "anymalvanilla": "Action Values (Vanilla Policy)", "anymalbf": "Action Values (Barrier Policy)"}
WINDOW_S = 2.0


def best(arm):
    scores = {os.path.basename(f).replace(f"_{EVAL_TAG}.json", ""): json.load(open(f))["vanilla_return"]
              for f in glob.glob(os.path.join(RES, "eval", f"{arm}_s*_{EVAL_TAG}.json"))}
    if not scores:
        raise SystemExit(f"no eval results for {arm}; pass --{arm}")
    return max(scores, key=scores.get)


def window(tr, t0):
    t = tr["t"]
    m = (t > t0) & (t <= t0 + WINDOW_S + 1e-9)
    names = [str(n) for n in tr["joint_names_sdk"]]
    return t[m] - t0, {j: tr["actions_sdk"][m, names.index(j)] for j in JOINTS}, tr["actions_sdk"][m]


def main():
    p = argparse.ArgumentParser()
    for arm in ARMS:
        p.add_argument(f"--{arm}", default=None)
    p.add_argument("--t0", type=float, default=2.0, help="window start (s); the script walks forward at 1 m/s in [1, 5)")
    a = p.parse_args()
    runs = {arm: getattr(a, arm) or best(arm) for arm in ARMS}
    trs = {k: dict(np.load(os.path.join(RES, "video", f"{v}_traj.npz"))) for k, v in runs.items()}
    seg = [s for s in trs[REF]["script"] if s[0] <= a.t0][-1]
    assert seg[1] > 0 and a.t0 + WINDOW_S <= 5.0, "window must lie inside the forward-walk segment"

    fig, axes = plt.subplots(1, len(runs), figsize=(5.5 * len(runs), 3.8), sharey=True, constrained_layout=True)
    for ax, arm in zip(axes, runs):
        t, acts, _ = window(trs[arm], a.t0)
        for j, (lab, col, ls) in JOINTS.items():
            ax.plot(t, acts[j], color=col, ls=ls, lw=1.6, label=lab)
        ax.set_title(f"{TITLES.get(arm, 'Action Values (' + ARMS[arm]['label'] + ')')}\n{runs[arm]}", fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0].set_ylabel("Action Value")
    fig.suptitle(f"Front shoulder-flexion (thigh) joints, raw policy output, forward walk at {seg[1]:.1f} m/s "
                 f"(t = {a.t0:.1f}-{a.t0 + WINDOW_S:.1f} s of the video run, nominal physics)", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"fig10_actions.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote", os.path.join(RES, "fig10_actions.png"))

    # the same window for every recorded seed: front-thigh range and mean |delta a| over all 12 joints
    lines = [f"# Fig. 10 window statistics (t = {a.t0:.1f}-{a.t0 + WINDOW_S:.1f} s, forward walk {seg[1]:.1f} m/s, raw actions)",
             "", "| run | front-thigh min | front-thigh max | front-thigh std | all-joint max abs | all-joint mean abs delta-a |",
             "|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(RES, "video", "*_traj.npz"))):
        tr = dict(np.load(f))
        if "actions_sdk" not in tr:
            continue
        _, acts, allj = window(tr, a.t0)
        ft = np.concatenate([acts[j] for j in JOINTS])
        lines.append(f"| {os.path.basename(f)[:-9]} | {ft.min():+.2f} | {ft.max():+.2f} | {ft.std():.2f} | "
                     f"{np.abs(allj).max():.2f} | {np.abs(np.diff(allj, axis=0)).mean():.3f} |")
    open(os.path.join(RES, "fig10_action_stats.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
