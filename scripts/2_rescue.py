"""Experiment 2: does a better alarm actually prevent falls? Same trials for every arm."""
import argparse
import json
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# name: (alarm signal, rescue?, brace?, planning latency in 20 ms steps[, compensate for it?])
ARMS = {
    "Walking policy alone": (None, False, False, 0),
    "Tilt alarm + rescue": ("Tilt", True, False, 0),
    "Capture alarm + rescue": ("Capture point", True, False, 0),
    "Learned alarm + rescue": ("Learned (GRU)", True, False, 0),
    "Learned + rescue, 100 ms delay": ("Learned (GRU)", True, False, 5),
    "Learned + rescue, delay predicted": ("Learned (GRU)", True, False, 5, True),
    "Learned + rescue + crouch": ("Learned (GRU)", True, True, 0),
    "Push known instantly + rescue": ("oracle", True, False, 0),
}
# For --shift runs with degraded sensors; needs results/adaptive_alarm.npz from 5_sensor_faults.py.
SENSOR_ARMS = {
    "Worst-case threshold + rescue": ("Worst case", True, False, 0),
    "Adaptive threshold + rescue": ("Adaptive", True, False, 0),
}
# Rescue by network instead of planning; needs results/rescue_net.pt from 7_fast_rescue.py.
# Last entry: who plans. "net", or the planner with that many candidates (default 32).
FAST_ARMS = {
    "Fast network": ("Learned (GRU)", True, False, 0, False, "net"),
    "Fast network, 20 ms late": ("Learned (GRU)", True, False, 1, False, "net"),
    "Fast network, push known": ("oracle", True, False, 0, False, "net"),
    "Teacher, instant": ("Learned (GRU)", True, False, 0, False, 128),
    "Fast network, retrained alarm": ("Retrained", True, False, 0, False, "net"),    # needs the two files below
}
RETRAINED = ROOT / "results" / "forecaster_anytime.pt", ROOT / "results" / "anytime.json"    # weights, threshold
_ctx = {}


def setup():
    import torch
    torch.set_num_threads(1)
    from g1guard.forecaster import GRUForecaster
    from g1guard.policy import WalkPolicy
    net = GRUForecaster()
    net.load_state_dict(torch.load(ROOT / "results" / "forecaster.pt"))
    th = json.loads((ROOT / "results" / "forecast.json").read_text())["methods"]
    path = ROOT / "results" / "adaptive_alarm.npz"
    _ctx["adaptive"] = dict(np.load(path)) if path.exists() else None
    _ctx.update(net=net.eval(), policy=WalkPolicy(), tau={k: v["0.05"]["threshold"] for k, v in th.items()})


def load_retrained(weights=RETRAINED[0], threshold=RETRAINED[1]):
    """Called only when an arm asks for the retrained alarm, so every other arm works without its files."""
    import torch
    from g1guard.forecaster import GRUForecaster
    net = GRUForecaster()
    net.load_state_dict(torch.load(weights))
    _ctx["retrained"] = net.eval(), float(json.loads(Path(threshold).read_text())["threshold"])


def make_alarm(kind, sim, sc):
    from g1guard.data import capture_distance
    from g1guard.forecaster import OnlineForecaster
    if kind is None:
        return lambda k, o: False
    if kind == "oracle":     # knows the exact moment each push lands; no real sensor does
        starts = [int(t / 0.02) + 1 for t in (sc.push_time, *(p[0] for p in sc.more_pushes))]
        return lambda k, o: any(k0 <= k < k0 + 50 for k0 in starts)
    if kind == "Retrained":
        if "retrained" not in _ctx:
            load_retrained()
        net, limit = _ctx["retrained"]
        g = OnlineForecaster(net)
        return lambda k, o: g(o) > limit
    tau = _ctx["tau"].get(kind, _ctx["tau"]["Learned (GRU)"])
    if kind == "Tilt":
        return lambda k, o: np.arccos(np.clip(-o[5], -1, 1)) > tau
    if kind == "Capture point":
        rng = np.random.default_rng([sc.seed, 2])
        noise = lambda: 0.05 * sc.noise * (sc.fault[4] if sim.t >= sc.fault_time else 1.0)
        return lambda k, o: capture_distance(sim, (None, sim.d.qvel + rng.normal(0, noise(), 18))) > tau
    f = OnlineForecaster(_ctx["net"])
    if kind in ("Worst case", "Adaptive"):
        from g1guard.sensor_health import AdaptiveAlarm, ThresholdShift
        a = _ctx["adaptive"]
        if kind == "Adaptive":
            return AdaptiveAlarm(f, ThresholdShift(a["anchors"], a["shifts"], a["limit"]), float(a["threshold"]))
        tau = float(a["worst_case"])
    return lambda k, o: f(o) > tau


def make_planner(arm, seed):
    from g1guard.fast_rescue import FastRescue
    from g1guard.rescue import RescuePlanner
    _, rescue, _, _, *rest = (ARMS | SENSOR_ARMS | FAST_ARMS)[arm]
    if not rescue:
        return None
    who = rest[1] if len(rest) > 1 else 32
    if who == "net":
        return FastRescue.load(ROOT / "results" / "rescue_net.pt")
    return RescuePlanner(_ctx["policy"], who, seed=[seed, 3])   # stream 3: independent of the scenario


def trial(job):
    from g1guard.sim import G1Sim, sample_scenario
    from g1guard.supervisor import run_supervised
    if not _ctx:
        setup()
    arm, seed, shift = job
    kind, _, brace, lat, *rest = (ARMS | SENSOR_ARMS | FAST_ARMS)[arm]
    sc = sample_scenario(seed, shift)
    sim = G1Sim(sc, _ctx["policy"])
    planner = make_planner(arm, seed)
    r = run_supervised(sim, make_alarm(kind, sim, sc), planner, brace, lat, bool(rest and rest[0]))
    if planner:
        planner.close()
    return arm, seed, asdict(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=400_000)  # the forecaster's held-out test block
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--out", default="rescue.json")
    ap.add_argument("--shift", default="none", help="sensor or world condition, see sim.sample_scenario")
    a = ap.parse_args()
    t0 = time.time()
    jobs = [(arm, a.seed0 + i, a.shift) for i in range(a.n) for arm in a.arms]
    R = {arm: {} for arm in a.arms}
    with Pool(12) as pool:
        for i, (arm, seed, r) in enumerate(pool.imap_unordered(trial, jobs, chunksize=2)):
            R[arm][seed] = r
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    seeds = [a.seed0 + i for i in range(a.n)]
    base = np.array([R[a.arms[0]][s]["fall"] >= 0 for s in seeds])
    for arm in a.arms:
        f = np.array([R[arm][s]["fall"] >= 0 for s in seeds])
        hs = np.array([R[arm][s]["head_speed"] for s in seeds], float)
        both = base & f
        print(f"{arm:32s} falls {f.mean():.3f}  prevented {(base & ~f).sum()}/{base.sum()}  caused {(~base & f).sum()}/{(~base).sum()}  "
              f"head speed {np.nanmedian(hs[both]):.2f} m/s")
    (ROOT / "results" / a.out).write_text(json.dumps({"seeds": seeds, "arms": R}))
    print(f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
