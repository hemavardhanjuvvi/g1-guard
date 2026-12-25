"""Experiment 4: a fast network in place of the slow planner.

    collect --n 300                              # a strong, slow planner (128 candidates) shows how it is done
    collect --seed0 2001000 --n 3000
    train --out results/cache/round0.pt          # first network
    collect --seed0 2010000 --n 2000 --driver results/cache/round0.pt    # it drives, the planner corrects
    train                                        # final network -> results/rescue_net.pt
                                                 # (the shipped round 0 trained for 4,000 steps, not 6,000)
    speed                                        # time per answer

Then compare on test trials with 2_rescue.py.
"""
import argparse
import importlib
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2 = importlib.import_module("2_rescue")
CACHE = ROOT / "results" / "cache"
TRAIN = 2_000_000   # seed blocks from here; development 2_500_000. Tests: 400_000 and 1_600_000, as before


class Recorder:
    """A planner that writes down every decision. (Module level: a local class would keep each simulator alive.)"""

    def __init__(self, planner, driver=None):
        self.planner, self.driver, self.targets, self.rows = planner, driver, planner.targets, []

    def plan(self, sensed, cmd, memory, last_action, t, previous=None, delay=0):
        from g1guard.fast_rescue import features
        if self.driver:     # the network acts, the planner only comments, starting from the network's answer
            p = self.driver.plan(sensed, cmd, memory, last_action, t)
            self.planner.plan(sensed, cmd, memory, last_action, t, p.params)
        else:
            p = self.planner.plan(sensed, cmd, memory, last_action, t, previous, delay)
        P, cost = self.planner.last
        self.rows.append((features(sensed, cmd, memory, last_action, t), P.astype(np.float32), cost.astype(np.float32)))
        return p


def collect_trial(job):
    """One rescued trial. Every plan is stored with all of its candidates and their costs."""
    from g1guard.fast_rescue import FastRescue
    from g1guard.rescue import RescuePlanner
    from g1guard.sim import G1Sim, sample_scenario
    from g1guard.supervisor import run_supervised
    if not E2._ctx:
        E2.setup()
    seed, samples, driver = job
    sc = sample_scenario(seed)
    sim, rec = G1Sim(sc, E2._ctx["policy"]), Recorder(RescuePlanner(E2._ctx["policy"], samples, seed=[seed, 3]), FastRescue.load(driver) if driver else None)
    r = run_supervised(sim, E2.make_alarm("Learned (GRU)", sim, sc), rec)
    rec.planner.close()
    return seed, r.fall, rec.rows


def collect(seed0, n, samples, driver=None, workers=12, block=200):
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for b in range(seed0, seed0 + n, block):
            path = CACHE / f"plans_{b}_{samples}.npz"
            if path.exists():
                continue
            out = pool.map(collect_trial, [(s, samples, driver) for s in range(b, min(b + block, seed0 + n))], chunksize=2)
            rows = [(seed, *r) for seed, _, rr in out for r in rr]
            who, X, P, J = zip(*rows)
            np.savez(path, X=np.array(X), P=np.array(P), J=np.array(J), seed=np.array(who),
                     fall=np.array([(s, f) for s, f, _ in out]))
            print(f"trials {b}+{block}: {len(X)} plans, {time.time() - t0:.0f}s", flush=True)


def fit(out):
    import torch
    from g1guard.fast_rescue import train
    torch.set_num_threads(8)
    D = [np.load(f) for f in sorted(CACHE.glob("plans_*_128.npz"))]
    if not D:
        sys.exit("No planner decisions found. Run the 'collect' step first.")
    X, P, J, who = (np.concatenate([d[k] for d in D]) for k in ("X", "P", "J", "seed"))
    print(f"{len(X)} decisions, {P.shape[0] * P.shape[1]} costs")
    torch.save(train(X, P, J, who).state_dict(), out)


def speed(n=400):
    """Milliseconds per answer on one core, network against planner, from the same states."""
    import torch
    from g1guard.sim import G1Sim, Scenario
    torch.set_num_threads(1)
    E2.setup()
    sim = G1Sim(Scenario(0), E2._ctx["policy"])
    who = {"Fast network": E2.make_planner("Fast network", 0), "Planner": E2.make_planner("Learned alarm + rescue", 0)}
    ms = {k: [] for k in who}
    for i in range(n):
        s = sim.sense()
        for k, p in who.items():
            if k == "Planner" and i % 20:
                continue
            t0 = time.perf_counter()
            p.plan(s, sim.cmd, sim.memory, sim.last_action, sim.t)
            ms[k].append(1e3 * (time.perf_counter() - t0))
        sim.step(sim.observe(s))
    for k, v in ms.items():
        print(f"{k:13s} median {np.median(v):7.2f} ms   99th percentile {np.percentile(v, 99):7.2f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["collect", "train", "speed"])
    ap.add_argument("--seed0", type=int, default=TRAIN)
    ap.add_argument("--n", type=int, default=3300)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--driver", help="network that acts while the planner labels")
    ap.add_argument("--out", default=str(ROOT / "results" / "rescue_net.pt"))
    a = ap.parse_args()
    if a.step == "collect":
        collect(a.seed0, a.n, a.samples, a.driver)
    elif a.step == "train":
        fit(a.out)
    else:
        speed()
