"""Fall forecasters. Each turns proprioception into a score per 20 ms step."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .calibration import START

HORIZON = 100  # label = "falls within the next 2 s if nobody intervenes"


class GRUForecaster(nn.Module):
    """Recurrent forecaster over exactly the inputs the walking policy already receives."""

    def __init__(self, hidden=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(47))
        self.register_buffer("std", torch.ones(47))
        self.gru = nn.GRU(47, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ELU(), nn.Linear(32, 1))

    def forward(self, obs, h=None):
        x, h = self.gru(((obs - self.mean) / self.std).clamp(-10, 10), h)
        return self.head(x).squeeze(-1), h


def targets_and_mask(fall, steps):
    """Per-step labels, and a mask that drops steps after the fall."""
    t = np.arange(steps)[None]
    f = np.asarray(fall)[:, None]
    y = (f >= 0) & (f - t <= HORIZON) & (t < f)
    mask = ((f < 0) | (t < f)) & (t >= START)
    return y.astype(np.float32), mask.astype(np.float32)


def train(data, val, epochs=25, seed=0, log=print):
    torch.manual_seed(seed)
    net = GRUForecaster()
    X = torch.from_numpy(data["obs"])
    y, m = map(torch.from_numpy, targets_and_mask(data["fall"], X.shape[1]))
    keep = X[m.bool()]
    net.mean.copy_(keep.mean(0)); net.std.copy_(keep.std(0) + 1e-3)
    Xv = torch.from_numpy(val["obs"])
    yv, mv = map(torch.from_numpy, targets_and_mask(val["fall"], Xv.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, epochs * (len(X) // 128 + 1))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    best, state = np.inf, None
    for e in range(epochs):
        net.train()
        for idx in torch.randperm(len(X)).split(128):
            loss = (bce(net(X[idx])[0], y[idx]) * m[idx]).sum() / m[idx].sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            vl = float((bce(net(Xv)[0], yv) * mv).sum() / mv.sum())
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        log(f"epoch {e:2d}  val loss {vl:.4f}")
    net.load_state_dict(state)
    return net.eval()


# --- Scores: all share the shape [trials, steps], so all get the same calibration ---

def score_gru(net, data):
    with torch.no_grad():
        return np.concatenate([net(torch.from_numpy(c))[0].numpy() for c in np.array_split(data["obs"], 20)])


def score_tilt(data):
    """Lean angle from vertical (rad): the usual fall detector on commercial robots."""
    return np.arccos(np.clip(-data["obs"][..., 5], -1, 1))


def score_tilt_rate(data):
    """Lean plus angular speed x 0.25 s: a linear look-ahead."""
    return score_tilt(data) + np.linalg.norm(data["obs"][..., :2] / 0.25, axis=-1) * 0.25


def score_capture(data):
    return data["capture"]


class OnlineForecaster:
    """Streams one observation at a time, as the robot would."""

    def __init__(self, net):
        self.net, self.h = net, None

    @torch.no_grad()
    def __call__(self, obs):
        s, self.h = self.net(torch.from_numpy(obs[None]), self.h)
        return float(s)
