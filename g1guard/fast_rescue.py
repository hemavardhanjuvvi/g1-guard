"""A network that answers like the rescue planner, in well under one control step.

The planner needs about 100 ms, which costs almost half of its rescues. The network sees what the planner
sees (sensed state, the walking policy's memory, gait phase) and returns the same ten plan parameters.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .rescue import LIMIT, SIGMA, Plan, RescuePlanner
from .sim import build_obs, gravity_in_body

N_FEATURES = 47 + 1 + 3 + 128


def features(sensed, cmd, memory, last_action, t):
    """Everything the planner conditions on, without the heading and position it is invariant to."""
    q, v = sensed
    obs = build_obs(q[None], v[None], np.asarray(cmd, float)[None], last_action, t)[0]
    w, u = q[3], q[4:7]                                          # world -> pelvis frame
    vel = v[:3] + 2 * np.cross(np.cross(v[:3], u) + w * v[:3], u)
    return np.concatenate([obs, [q[2]], vel, memory[0][0], memory[1][0]]).astype(np.float32)


def _mlp(n_in, n_out, width):
    return nn.Sequential(nn.Linear(n_in, width), nn.LayerNorm(width), nn.ELU(), nn.Linear(width, width), nn.ELU(),
                         nn.Linear(width, width), nn.ELU(), nn.Linear(width, n_out))


class RescueNet(nn.Module):
    """State -> plan parameters, as a bounded change to "carry on as commanded"."""

    def __init__(self, width=256):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))
        self.register_buffer("limit", torch.tensor(LIMIT, dtype=torch.float32))
        self.register_buffer("sigma", torch.tensor(SIGMA, dtype=torch.float32))
        self.net = _mlp(N_FEATURES, 10, width)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        cmd = x[..., 6:9] / x.new_tensor([2.0, 2.0, 0.25])
        base = nn.functional.pad(cmd, (0, 7))
        y = base + self.net(((x - self.mean) / self.std).clamp(-8, 8)) * self.sigma
        return torch.maximum(torch.minimum(y, self.limit), -self.limit)


class CostNet(nn.Module):
    """(state, plan) -> the cost the planner would have simulated. Used in training only."""

    def __init__(self, width=384):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))
        self.register_buffer("sigma", torch.tensor(SIGMA, dtype=torch.float32))
        self.net = _mlp(N_FEATURES + 10, 1, width)

    def forward(self, x, p):
        return self.net(torch.cat([((x - self.mean) / self.std).clamp(-8, 8), p / self.sigma], -1)).squeeze(-1)


def train(X, P, J, seed_of, steps=6000, copy=0.3, n_costs=3, seed=0, log=print):
    """Fit a :class:`RescueNet` to planner decisions.

    X [n,F] states, P [n,k,10] candidates, J [n,k] simulated costs, seed_of [n] trial of each state.
    Copying only the winner averages over different good answers, and the average can be a bad one. So a cost
    model first learns from all candidates, and the network is then trained to score well under it while
    staying near the winner.
    """
    torch.manual_seed(seed)
    held = np.asarray(seed_of) % 10 == 0
    X, P = torch.as_tensor(X), torch.as_tensor(P)
    Y = torch.log1p(torch.as_tensor(J).clamp(max=50))
    best = P[torch.arange(len(P)), Y.argmin(1)]
    tr, va = torch.as_tensor(np.where(~held)[0]), torch.as_tensor(np.where(held)[0])
    costs, net = [CostNet() for _ in range(n_costs)], RescueNet()
    for m in costs + [net]:
        m.mean.copy_(X[tr].mean(0)); m.std.copy_(X[tr].std(0) + 1e-2)

    def optimiser(params):
        o = torch.optim.AdamW(params, 1e-3, weight_decay=1e-3)
        return o, torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)

    opt, sched = optimiser([p for c in costs for p in c.parameters()])
    for _ in range(steps):
        i, j = tr[torch.randint(len(tr), (256,))], torch.randint(P.shape[1], (256, 8))
        x, p, y = X[i][:, None].expand(-1, 8, -1), P[i[:, None], j], Y[i[:, None], j]
        loss = sum(((c(x, p) - y) ** 2).mean() for c in costs)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        guess = torch.stack([c(X[va][:, None].expand(-1, P.shape[1], -1), P[va]) for c in costs]).mean(0)
        log(f"cost model: held-out R2 {1 - ((guess - Y[va]) ** 2).mean() / Y[va].var():.3f}")
    for c in costs:
        c.requires_grad_(False)

    opt, sched = optimiser(net.parameters())
    for _ in range(steps):
        i = tr[torch.randint(len(tr), (256,))]
        a = net(X[i])
        v = torch.stack([c(X[i], a) for c in costs])
        near = nn.functional.smooth_l1_loss(a / net.sigma, best[i] / net.sigma)
        loss = copy * near + (v.mean(0) + v.std(0)).mean()     # the spread term distrusts answers the models disagree on
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


class FastRescue:
    """Drop-in replacement for :class:`RescuePlanner` in the supervisor."""

    targets = staticmethod(RescuePlanner.targets)

    def __init__(self, net: RescueNet):
        self.net = net

    @classmethod
    def load(cls, path):
        net = RescueNet()
        net.load_state_dict(torch.load(path))
        return cls(net.eval())

    @torch.no_grad()
    def plan(self, sensed, cmd, memory, last_action, t, previous=None, delay=0) -> Plan:
        x = torch.from_numpy(features(sensed, cmd, memory, last_action, t)[None])
        return Plan(self.net(x)[0].numpy().astype(float), True, 1.0)

    def close(self):
        pass
