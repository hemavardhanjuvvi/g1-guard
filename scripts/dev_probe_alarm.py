"""Does an alarm still work for pushes and sensors unlike those it was trained on? Development only.

    python scripts/dev_probe_alarm.py results/forecaster.pt 1.9133
    python scripts/dev_probe_alarm.py results/forecaster_anytime.pt 3.744 --later 17   # after the last training push
    python scripts/dev_probe_alarm.py results/forecaster_anytime.pt 3.744 --rescue     # also: what does a false alarm cost?

In all training data a push lasts 0.08 to 0.2 s and acts at the trunk's centre of mass, so it never tips the robot directly.
Each probe changes one of these on the same walks, with the same strength (N s) and direction:
    usual  as in training
    brief  lasts 0.02 s
    long   lasts 0.4 to 0.6 s
    high   acts 0.35 m above the centre of mass
    noisy  as usual, but every sensor has 4 times its normal noise
The alarm is judged on unaided walks. --rescue repeats them with the fast rescue network acting on it.
One process, about 5 min. Unaided walks are kept in results/cache/reviewer/, so checking a second alarm takes seconds.
"""
import argparse
import importlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2 = importlib.import_module("2_rescue")
from g1guard.calibration import START, binomial_ci
from g1guard.forecaster import GRUForecaster, OnlineForecaster
from g1guard.policy import WalkPolicy
from g1guard.sim import G1Sim, sample_scenario
from g1guard.supervisor import run_supervised

SEED0, PROBES, HEIGHT = 5_020_000, ("usual", "brief", "long", "high", "noisy"), 0.35


def setup(seed, probe, later):
    """Returns (scenario, first step of the push, torque(sim, k) to call before each step)."""
    sc = sample_scenario(seed, "all_x4" if probe == "noisy" else "none")
    seconds = {"brief": 0.02, "long": np.random.default_rng([seed, 9]).uniform(0.4, 0.6)}.get(probe, sc.push_duration)
    first, n = round((sc.push_time + later) / 0.02), max(1, round(seconds / 0.02))     # whole control steps
    sc = replace(sc, push_time=first * 0.02 - 1e-6, push_duration=n * 0.02)
    fx, fy = sc.push_impulse / sc.push_duration * np.array([np.cos(sc.push_dir), np.sin(sc.push_dir)])

    def torque(sim, k):
        if probe == "high":                                                            # G1Sim adds the force, this adds its torque
            sim.d.xfrc_applied[1, 3:5] = np.array([-fy, fx]) * HEIGHT * (first <= k < first + n)
    return sc, first, torque


def walk(seed, probe, later, policy):
    """Returns (observations up to the fall or the end, fall step or -1, first step that can feel the push)."""
    sc, first, torque = setup(seed, probe, later)
    sim, seen = G1Sim(sc, policy), []
    for k in range(first + 165):                                                       # 3.3 s after the push, as in training
        torque(sim, k)
        obs = sim.observe(sim.sense())
        seen.append(obs[0])
        sim.step(obs)
        if sim.is_fallen():
            return np.array(seen), k + 1, first + 1
    return np.array(seen), -1, first + 1


def helped_walk(seed, probe, later, policy, net, threshold):
    """The same walk with the fast rescue network acting on the alarm. True if the robot stays up."""
    sc, first, torque = setup(seed, probe, later)
    f = OnlineForecaster(net)
    r = run_supervised(G1Sim(sc, policy), lambda k, o: f(o) > threshold, E2.make_planner("Fast network", seed),
                       steps=first + 165, on_step=lambda sim, k, mode: torque(sim, k))
    return r.fall < 0


def walks(probe, n, later):
    path = ROOT / "results" / "cache" / "reviewer" / f"probe_{probe}_{later:g}_{n}.npz"
    if not path.exists():
        policy = WalkPolicy()
        obs, fall, push = zip(*(walk(SEED0 + i, probe, later, policy) for i in range(n)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, obs=np.concatenate(obs), length=[len(o) for o in obs], fall=fall, push=push)
    d = np.load(path)
    return np.split(d["obs"], np.cumsum(d["length"])[:-1]), d["fall"], d["push"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("forecaster", type=Path)
    ap.add_argument("threshold", type=float)
    ap.add_argument("--n", type=int, default=150, help="walks per probe")
    ap.add_argument("--later", type=float, default=0.0, help="seconds added to the usual push time of 2.5 to 3.3 s")
    ap.add_argument("--probes", nargs="+", choices=PROBES, default=PROBES)
    ap.add_argument("--rescue", action="store_true", help="also run every walk with the rescue network (about 1 s each)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = GRUForecaster()
    net.load_state_dict(torch.load(a.forecaster))
    net.eval()
    print("probe  falls  push to fall  push to alarm  warned 0.3 s ahead   false alarms after push   alarm before push")
    for probe in a.probes:
        whole, delay, lead, false, early = [], [], [], [], 0
        for obs, fall, push in zip(*walks(probe, a.n, a.later)):
            with torch.no_grad():
                on = net(torch.from_numpy(obs[None]))[0][0].numpy() > a.threshold
            on[:START] = False
            early += on[:push].any()
            hit = np.flatnonzero(on[push:])
            if fall < 0:
                false.append(len(hit) > 0)
            else:                                  # no alarm before the fall: infinite delay, no lead
                whole.append((fall - push) * 0.02)
                delay.append(hit[0] * 0.02 if len(hit) else np.inf)
                lead.append(whole[-1] - delay[-1])
        warned = int(np.sum(np.array(lead) >= 0.3 - 1e-9))
        (l1, h1), (l2, h2) = binomial_ci(warned, len(lead)), binomial_ci(sum(false), len(false))
        print(f"{probe:6s} {len(lead):4d} {np.median(whole):10.2f} s {np.median(delay):12.2f} s     {warned / len(lead):4.0%} [{l1:.0%}, {h1:.0%}]"
              f"{sum(false):9d} of {len(false):3d} = {np.mean(false):3.0%} [{l2:.0%}, {h2:.0%}] {early:8d} of {a.n}", flush=True)
        if a.rescue:
            policy, fell = WalkPolicy(), walks(probe, a.n, a.later)[1] >= 0
            up = np.array([helped_walk(SEED0 + i, probe, a.later, policy, net, a.threshold) for i in range(a.n)])
            print(f"       with the rescue network: {(fell & up).sum()} of {fell.sum()} falls prevented, "
                  f"{(~fell & ~up).sum()} falls caused in {(~fell).sum()} safe walks", flush=True)


if __name__ == "__main__":
    main()
