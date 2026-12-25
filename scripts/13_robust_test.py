"""Experiment 7: does the alarm trained on noisy sensors and varied pushes hold up where the any-time alarm failed?

    python scripts/13_robust_test.py              # 400 new walks per condition, run once -> results/robust_test.json
    python scripts/13_robust_test.py --analyse

Fixed in advance:
  1. false alarms in at most 5% of safe unaided walks in each calibrated condition (usual, noisy, brief, high)
  2. with healthy sensors and usual pushes, survival is not worse than with the any-time alarm (paired exact test)
  3. with noisy sensors, survival is better than with the original alarm (paired exact test)
"long" and "noisy x3" are not calibrated; "quiet" is 13 s of walking with noisy sensors and no push.
"""
import argparse
import importlib
import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2, E10, E11 = (importlib.import_module(m) for m in ("2_rescue", "10_anytime_data", "11_anytime_test"))
ALARMS = {"original": ("forecaster.pt", "forecast.json"), "any-time": ("forecaster_anytime.pt", "anytime.json"), "robust": ("forecaster_robust.pt", "robust.json")}
KINDS, OUT, _nets = ["usual", "noisy", "brief", "high", "long", "noisy x3", "quiet"], ROOT / "results/robust_test.json", {}


def setup():
    import torch
    from g1guard.forecaster import GRUForecaster
    E2.setup()
    for name, (weights, info) in ALARMS.items():
        net, d = GRUForecaster(), json.loads((ROOT / "results" / info).read_text())
        net.load_state_dict(torch.load(ROOT / "results" / weights))
        _nets[name] = net.eval(), d["threshold"] if "threshold" in d else d["methods"]["Learned (GRU)"]["0.05"]["threshold"]


def scenario(seed, kind):
    if kind == "quiet":
        return replace(E10.change(E10.base(seed, "single")[0], "noisy", seed), push_impulse=0.0), 650
    sc, steps, _ = E10.scenario(seed, "single:" + ("usual" if kind == "noisy x3" else kind))
    return (replace(sc, fault=(3.0,) * 5) if kind == "noisy x3" else sc), steps


def listen(name):
    from g1guard.forecaster import OnlineForecaster
    net, tau = _nets[name]
    f = OnlineForecaster(net)
    return lambda k, o: f(o) > tau


def trial(job):
    from g1guard.sim import G1Sim
    from g1guard.supervisor import run_supervised
    arm, seed, kind = job
    sc, steps = scenario(seed, kind)
    alone = arm == "alone"
    alarm = E11.OpenLoop({n: listen(n) for n in ALARMS}) if alone else listen(arm)
    r = run_supervised(G1Sim(sc, E2._ctx["policy"]), alarm, None if alone else E2.make_planner("Fast network", seed), steps=steps)
    out = {"fall": r.fall, "alarm": r.alarm, "pushes": E11.push_starts(sc)}
    return arm, seed, kind, out | ({"open": alarm.record(r.fall if r.fall >= 0 else steps)} if alone else {})


def analyse(D):
    A = importlib.import_module("12_anytime_figure")
    seeds = [str(D["seed0"] + i) for i in range(D["n"])]
    for kind in KINDS:
        W = {a: [D["arms"][a][kind][s] for s in seeds] for a in D["arms"]}
        up = {a: [r["fall"] < 0 for r in rows] for a, rows in W.items()}
        falls = sum(not x for x in up["alone"])
        print(f"\n== {kind}: {falls} falls, {len(seeds) - falls} safe walks")
        for a in ALARMS:
            s = A.alarm_stats([(r["fall"], r["open"][a]["first"], r["open"][a]["on"], r["pushes"]) for r in W["alone"]])
            saved, hurt = (sum(x == want and y != want for x, y in zip(up["alone"], up[a])) for want in (False, True))
            print(f"{a:9s} false alarms {A.show(s['false'])}  prevented {A.show(A.rate(saved, falls))}  caused {hurt}  warned {s['warned'][2]:.0f}%")
        for b in ("any-time", "original"):
            print("robust vs {}: {}:{} p={:.1e}".format(b, *A.paired(up["robust"], up[b])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=6_500_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if not a.analyse:
        if a.out.exists():
            ap.error(f"{a.out} exists; the test is meant to run once")
        arms = ["alone", *ALARMS]
        R = {arm: {k: {} for k in KINDS} for arm in arms}
        with Pool(a.workers, setup, maxtasksperchild=100) as pool:
            for arm, seed, kind, r in pool.imap_unordered(trial, [(x, a.seed0 + i, k) for i in range(a.n) for k in KINDS for x in arms], chunksize=4):
                R[arm][kind][seed] = r
        a.out.write_text(json.dumps({"seed0": a.seed0, "n": a.n, "arms": R}))
    analyse(json.loads(a.out.read_text()))


if __name__ == "__main__":
    main()
