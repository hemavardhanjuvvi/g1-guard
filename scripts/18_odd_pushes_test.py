"""Experiment 10: the switch with a quick alarm that knows short and high pushes, in two versions.

    python scripts/18_odd_pushes_test.py              # 400 new walks per condition, run once -> results/odd_pushes_test.json
    python scripts/18_odd_pushes_test.py --analyse

"early" is calibrated for steady and sudden noise and for pushes of 0.02 s; "strict" also for pushes 0.35 m higher.
"current" is the switch with the quick noise check. Fixed in advance (survival: paired exact test, 0.05):
  1. false alarms: in no condition that a version is calibrated for is the rate significantly above 5% (one-sided exact
     binomial test, 0.05 each). With about 220 safe walks that allows up to 16 false alarms; the measured rates are reported too
  2. brief: both versions give fewer false alarms than the current switch; high: the strict one does (paired exact test)
  3. usual: the strict version prevents more falls than the robust alarm, the only earlier one that held in every condition
  4. usual: the early version does not survive less than the current switch
"long" (0.4 to 0.6 s) is reported only.
"""
import argparse
import importlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E13 = importlib.import_module("13_robust_test")
ARMS = "robust", "current", "early", "strict"
KINDS, OUT = ("usual", "x1.5", "x2", "noisy", "onset", "brief", "high", "long"), ROOT / "results/odd_pushes_test.json"
SETTINGS = {"current": "switch_sudden.json", "early": "switch_early.json", "strict": "switch_strict.json"}
_listen, _switch = E13.listen, {}


def listen(name):
    return _switch[name]() if name in _switch else _listen(name)


# Every worker imports this file again, so these reach E13.trial there too.
E13.listen, E13.ALARMS = listen, {k: E13.ALARMS.get(k) for k in ARMS}


def setup():
    from g1guard.sensor_health import load_switch
    alarms = E13.ALARMS
    E13.ALARMS = {k: v for k, v in alarms.items() if v}
    E13.setup()
    E13.ALARMS = alarms
    _switch.update({k: load_switch(ROOT / "results", v) for k, v in SETTINGS.items()})


def trial(job):
    return E13.trial(job)


def analyse(D):
    A = importlib.import_module("12_anytime_figure")
    for kind in KINDS:
        W = {a: [D["arms"][a][kind][str(D["seed0"] + i)] for i in range(D["n"])] for a in D["arms"]}
        up = {a: [r["fall"] < 0 for r in rows] for a, rows in W.items()}
        falls = sum(not x for x in up["alone"])
        print(f"\n== {kind}: {falls} falls, {D['n'] - falls} safe walks")
        for a in ARMS:
            s = A.alarm_stats([(r["fall"], r["open"][a]["first"], r["open"][a]["on"], r["pushes"]) for r in W["alone"]])
            saved, hurt = (sum(x == want and y != want for x, y in zip(up["alone"], up[a])) for want in (False, True))
            print(f"{a:9s} false alarms {A.show(s['false'])}  prevented {A.show(A.rate(saved, falls))}  caused {hurt}  warned {s['warned'][2]:.0f}%")
        safe = [r for r in W["alone"] if r["fall"] < 0]
        quiet = {a: [r["open"][a]["first"] < 0 for r in safe] for a in ARMS}
        for x in ("early", "strict"):
            k = len(safe) - sum(quiet[x])
            print(f"{x}: above 5%? p={binomtest(k, len(safe), 0.05, alternative='greater').pvalue:.2f}; "
                  + "fewer:more false alarms than current {}:{} p={:.1e}; survival better:worse ".format(*A.paired(quiet[x], quiet["current"]))
                  + "  ".join("vs {} {}:{} p={:.1e}".format(b, *A.paired(up[x], up[b])) for b in ARMS[:2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=10_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if not a.analyse:
        if a.out.exists():
            ap.error(f"{a.out} exists; the test is meant to run once")
        arms = ["alone", *ARMS]
        R = {arm: {k: {} for k in KINDS} for arm in arms}
        with Pool(a.workers, setup, maxtasksperchild=100) as pool:
            for arm, seed, kind, r in pool.imap_unordered(trial, [(x, a.seed0 + i, k) for i in range(a.n) for k in KINDS for x in arms], chunksize=4):
                R[arm][kind][seed] = r
        a.out.write_text(json.dumps({"seed0": a.seed0, "n": a.n, "arms": R}))
    analyse(json.loads(a.out.read_text()))


if __name__ == "__main__":
    main()
