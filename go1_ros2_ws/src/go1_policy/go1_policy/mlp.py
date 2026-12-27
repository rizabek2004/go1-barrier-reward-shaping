"""The policy network (rsl-rl actor MLP, ELU) evaluated with numpy, float32 like the TorchScript export."""

from __future__ import annotations

import numpy as np


class NumpyMLP:
    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray]):
        self.weights = [np.ascontiguousarray(w, dtype=np.float32) for w in weights]  # (out, in) like torch Linear
        self.biases = [np.ascontiguousarray(b, dtype=np.float32) for b in biases]

    @classmethod
    def from_npz(cls, path: str) -> "NumpyMLP":
        d = np.load(path)
        if str(d["activation"]) != "elu":
            raise ValueError(f"{path}: unsupported activation {d['activation']}")
        n = int(d["num_layers"])
        return cls([d[f"w{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)])

    @property
    def input_dim(self) -> int:
        return self.weights[0].shape[1]

    @property
    def output_dim(self) -> int:
        return self.weights[-1].shape[0]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < last:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0))).astype(np.float32)  # ELU, alpha 1
        return h
