"""Convert the exported Isaac Lab policies (isaaclab_bf/results_sim_to_real/deploy/<run>/policy.pt) to numpy weights
for go1_policy, which runs the MLP with numpy only (ROS 2 Humble's system Python has no torch).

For every run: go1_policy/policies/<run>/{weights.npz, deploy_config.yaml}. weights.npz holds the Linear layers
(w0, b0, w1, b1, ...), the activation, and a reference batch (check_x, check_y) computed by the TorchScript module on
random inputs so the tests can check the numpy forward pass against it.

Run with the Isaac Lab Python (it has torch):
  ~/miniconda3/envs/isaaclab/bin/python tools/export_policies.py [--deploy_dir ...] [--runs trotdrbfposvel_s1 ...]
"""

import argparse
import glob
import os
import shutil

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
DEFAULT_DEPLOY = os.path.join(os.path.dirname(WS), "isaaclab_bf", "results_sim_to_real", "deploy")
OUT = os.path.join(WS, "src", "go1_policy", "policies")


def export(run_dir: str, out_root: str) -> str:
    run = os.path.basename(run_dir.rstrip("/"))
    m = torch.jit.load(os.path.join(run_dir, "policy.pt"), map_location="cpu").eval()
    names = [n for n, mod in m.named_modules()]
    assert "normalizer" in names and m.normalizer.original_name == "Identity", "policy has an observation normalizer"
    layers = sorted({k.split(".")[1] for k in m.state_dict() if k.startswith("actor.")}, key=int)
    acts = {getattr(m.actor, s).original_name for s in dict(m.actor.named_children()) if s not in layers}
    assert acts == {"ELU"}, f"unexpected activations {acts}"
    sd = m.state_dict()
    arrays = {}
    for i, idx in enumerate(layers):
        arrays[f"w{i}"] = sd[f"actor.{idx}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"actor.{idx}.bias"].numpy().astype(np.float32)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(256, arrays["w0"].shape[1], generator=g) * 2.0
    with torch.inference_mode():
        y = m(x)
    od = os.path.join(out_root, run)
    os.makedirs(od, exist_ok=True)
    np.savez(os.path.join(od, "weights.npz"), num_layers=np.int64(len(layers)), activation=np.array("elu"),
             check_x=x.numpy().astype(np.float32), check_y=y.numpy().astype(np.float32), **arrays)
    shutil.copy(os.path.join(run_dir, "deploy_config.yaml"), os.path.join(od, "deploy_config.yaml"))
    shape = " -> ".join(str(arrays[f"w{i}"].shape[1]) for i in range(len(layers))) + f" -> {arrays[f'w{len(layers) - 1}'].shape[0]}"
    print(f"{run}: {shape} (ELU) -> {od}")
    return od


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deploy_dir", default=DEFAULT_DEPLOY)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    runs = a.runs or sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.deploy_dir, "*")) if os.path.isdir(p))
    for r in runs:
        export(os.path.join(a.deploy_dir, r), a.out)


if __name__ == "__main__":
    main()
