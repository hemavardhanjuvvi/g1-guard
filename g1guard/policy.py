"""NumPy re-implementation of Unitree's pretrained G1 walking policy (LSTM + MLP).

The policy ships as TorchScript with a hidden state stored inside the module,
which makes batching and state cloning awkward. The rescue planner has to branch
the policy from its *current* memory into K imagined futures, so the memory is an
explicit value here. tests/test_core.py checks it against torch.nn.LSTM and torch.nn.Linear.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "g1"
OBS_DIM, ACT_DIM = 47, 12


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class WalkPolicy:
    """Stateless policy: ``action, memory = policy(obs, memory)`` for a batch of rows."""

    def __init__(self, weights: Path = ASSETS / "policy.npz"):
        w = np.load(weights)
        self.w_ih, self.w_hh = w["w_ih"].T, w["w_hh"].T
        self.b = w["b_ih"] + w["b_hh"]
        self.layers = [(w[f"W{i}"].T, w[f"b{i}"]) for i in range(int(w["n_layers"]))]
        self.hidden = self.w_hh.shape[0]

    def init_memory(self, n: int = 1):
        return np.zeros((n, self.hidden), np.float32), np.zeros((n, self.hidden), np.float32)

    def __call__(self, obs, memory):
        h, c = memory
        gates = obs @ self.w_ih + h @ self.w_hh + self.b
        i, f, g, o = np.split(gates, 4, axis=1)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)
        x = h
        for k, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if k < len(self.layers) - 1:
                x = _elu(x)
        return x, (h, c)


def export_weights(src: Path = ASSETS / "motion.pt", dst: Path = ASSETS / "policy.npz"):
    """Convert the TorchScript checkpoint into plain arrays without unpickling it.

    Recent PyTorch releases dropped ``torch.jit.load``. The archive is a zip of raw
    little-endian float32 buffers, and the module source inside it fixes the layout:
    LSTM(47, 64) -> Linear(64, 32) -> ELU -> Linear(32, 12).
    """
    shapes = {"W0": (2, (32, 64)), "b0": (3, (32,)), "W1": (4, (12, 32)), "b1": (5, (12,)),
              "w_ih": (6, (256, 47)), "w_hh": (7, (256, 64)), "b_ih": (8, (256,)), "b_hh": (9, (256,))}
    with zipfile.ZipFile(src) as z:
        root = z.namelist()[0].split("/")[0]
        # reshape() raises if a buffer is not exactly the expected size
        out = {k: np.frombuffer(z.read(f"{root}/data/{i}"), "<f4").reshape(shape)
               for k, (i, shape) in shapes.items()}
    np.savez(dst, n_layers=2, **out)
    return out


if __name__ == "__main__":
    for k, v in export_weights().items():
        print(k, v.shape)
