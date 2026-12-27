"""Fig. 8 of the paper from the TensorBoard logs: 2x3 panels, mean +- std over seeds, one curve per arm (arms.py).

Also writes a supplementary figure (arms.SUPP: barrier return and its h / h_dot parts, near-limit fraction, episode
length, power, ...). The panels are batch-specific (arms.FIG8): batch 5 has no pitch or height command, so its
angle-tracking and jump-height panels are replaced by the vanilla-reward return and the yaw-rate error.
Usage: python plot_fig8.py [--logs logs/rsl_rl/bf_go1] [--smooth 0.9]
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from tbparse import SummaryReader  # noqa: E402

from arms import ARMS, FIG8, RUN_RE, SUPP  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def ema(x, a):
    if a <= 0:
        return x
    out, m = np.empty_like(x), x[0]
    for i, v in enumerate(x):
        m = a * m + (1 - a) * v
        out[i] = m
    return out


def load_runs(root, pattern=RUN_RE):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        m = re.search(rf"_{pattern}$", d)
        if not m or not glob.glob(os.path.join(d, "events.out.tfevents*")):
            continue
        agent = yaml.unsafe_load(open(os.path.join(d, "params", "agent.yaml")))
        env = yaml.unsafe_load(open(os.path.join(d, "params", "env.yaml")))
        steps_per_iter = agent["num_steps_per_env"] * env["scene"]["num_envs"]
        df = SummaryReader(d, pivot=False, extra_columns={"wall_time"}).scalars
        series = {}
        for tag, g in df.groupby("tag"):
            if tag.startswith("BF/"):  # rsl_rl logs keys containing "/" verbatim
                # a resumed run's folder holds the event files of both parts; where they overlap keep the first part's
                # values (the resumed part restarts every episode, so its first episode statistics are partial)
                g = g.sort_values(["step", "wall_time"]).drop_duplicates("step", keep="first")
                series[tag[3:]] = (g["step"].to_numpy() * steps_per_iter, g["value"].to_numpy())
        runs.setdefault(m.group(1), {})[int(m.group(2))] = series
    return runs


def plot(runs, panels, shape, path, smooth):
    fig, axes = plt.subplots(*shape, figsize=(5.0 * shape[1], 3.6 * shape[0]), constrained_layout=True)
    for ax, (key, title, ylabel) in zip(np.ravel(axes), panels):
        for arm, st in ARMS.items():
            seeds = [s[key] for s in runs.get(arm, {}).values() if key in s]
            if not seeds:
                continue
            n = min(len(x) for x, _ in seeds)
            x = seeds[0][0][:n]
            ys = np.stack([ema(y[:n], smooth) for _, y in seeds])
            mu, sd = ys.mean(0), ys.std(0)
            ax.plot(x, mu, color=st["color"], ls=st["ls"], lw=2, label=f"{st['label']} (n={len(seeds)})")
            if len(seeds) > 1:
                lo_b, hi_b = mu - sd, mu + sd
                if key == "near_limit_frac":  # a fraction: keep the band inside [0, 1]
                    lo_b, hi_b = np.clip(lo_b, 0, 1), np.clip(hi_b, 0, 1)
                ax.fill_between(x, lo_b, hi_b, color=st["color"], alpha=0.18, lw=0)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Steps")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default=os.path.join(HERE, "logs", "rsl_rl", "bf_go1"))
    p.add_argument("--smooth", type=float, default=0.9)
    a = p.parse_args()
    runs = load_runs(a.logs)
    for arm, seeds in runs.items():
        print(arm, "seeds:", sorted(seeds))
    out = os.environ.get("BF_RESULTS", os.path.join(HERE, "results"))
    os.makedirs(out, exist_ok=True)
    plot(runs, FIG8, (2, 3), os.path.join(out, "fig8_go1_training"), a.smooth)
    plot(runs, SUPP, (-(-len(SUPP) // 3), 3), os.path.join(out, "fig8_supplement"), a.smooth)


if __name__ == "__main__":
    main()
