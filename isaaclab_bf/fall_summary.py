"""Barrier / vanilla tracking ratios and falls from diag_falls.py (results/fall_diag/<run>.json, 4096 episodes per
policy), per seed and as the mean of the seeds' ratios, over all episodes and over the episodes without a fall.
Usage: python fall_summary.py [--pre trot|trotnr]
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["vel_err_sq", "yaw_err_sq", "pitch_err_sq", "height_err_sq"]


def load(run):
    p = os.path.join(os.environ.get("BF_RESULTS", os.path.join(HERE, "results")), "fall_diag", f"{run}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default="trot")
    a = ap.parse_args()
    print("| arm | seed | falls (barrier / vanilla) | " + " | ".join(f"{k} all / no fall" for k in KEYS) + " |")
    print("|---" * (3 + len(KEYS)) + "|")
    for arm in (f"{a.pre}bfpos", f"{a.pre}bfposvel"):
        per = []
        for seed in (1, 2, 3):
            b, v = load(f"{arm}_s{seed}"), load(f"{a.pre}vanilla_s{seed}")
            if b is None or v is None:
                continue
            r = {k: (b["tracking"][k]["all"] / v["tracking"][k]["all"], b["tracking"][k]["no_fall"] / v["tracking"][k]["no_fall"])
                 for k in KEYS}
            per.append((r, b["falls"], v["falls"]))
            print(f"| {arm} | {seed} | {b['falls']} / {v['falls']} | " + " | ".join(f"{x[0]:.2f} / {x[1]:.2f}" for x in r.values()) + " |")
        if len(per) > 1:
            m = {k: (sum(p[0][k][0] for p in per) / len(per), sum(p[0][k][1] for p in per) / len(per)) for k in KEYS}
            fb, fv = sum(p[1] for p in per), sum(p[2] for p in per)
            print(f"| {arm} | mean of {len(per)} | {fb} / {fv} | " + " | ".join(f"{x[0]:.2f} / {x[1]:.2f}" for x in m.values()) + " |")


if __name__ == "__main__":
    main()
