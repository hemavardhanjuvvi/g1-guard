"""Experiment 11: start the rescue at the first sign and cancel it if the alarm settles.

    python scripts/20_cancel_test.py              # 400 new walks per condition, run once -> results/cancel_test.json
    python scripts/20_cancel_test.py --analyse

"cancel" starts tentatively when the current switch comes within a margin of alarming; the early switch confirms, with a threshold
calibrated for tentative rescues. Its false alarms are confirmed rescues on walks that are safe unaided; tentative starts are
reported beside them. "current" and "early" are the switches of experiments 9 and 10. Fixed in advance (0.05 each):
  1. cancel: confirmed false alarms not significantly above 5% in any calibrated condition (one-sided exact binomial test)
  2. usual: more walks survive with cancel than with the current switch (paired exact test)
  3. brief: cancel gives fewer false alarms than the current switch, and does not survive less (paired exact tests)
  4. in no condition does cancel survive less than the current switch (paired exact test)
"high" is not calibrated.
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
KINDS, OUT, LOAD = ("usual", "x1.5", "x2", "noisy", "onset", "brief", "high"), ROOT / "results/cancel_test.json", {}
ARMS = "alone", "current", "early", "cancel"


def setup():
    from g1guard.sensor_health import load_switch, load_two_stage
    E13.E2.setup()
    LOAD.update({k: (load_switch(ROOT / "results", f), None) for k, f in (("current", "switch_sudden.json"), ("early", "switch_early.json"))},
                cancel=load_two_stage(ROOT / "results"), alone=(lambda: lambda k, o: False, None))


def trial(job):
    from g1guard.sim import G1Sim
    from g1guard.supervisor import run_supervised
    arm, seed, kind = job
    sc, steps = E13.scenario(seed, kind)
    build, tentative = LOAD[arm]
    r = run_supervised(G1Sim(sc, E13.E2._ctx["policy"]), build(), None if arm == "alone" else E13.E2.make_planner("Fast network", seed),
                       steps=steps, tentative=tentative)
    return arm, seed, kind, {"fall": r.fall, "started": r.alarm, "sure": r.confirmed if tentative else r.alarm,
                             "cancelled": r.cancelled, "helped": r.helped}


def analyse(D):
    A = importlib.import_module("12_anytime_figure")
    for kind in KINDS:
        W = {a: [D["arms"][a][kind][str(D["seed0"] + i)] for i in range(D["n"])] for a in ARMS}
        up = {a: [r["fall"] < 0 for r in rows] for a, rows in W.items()}
        base = up["alone"]
        falls, safe = sum(not x for x in base), [i for i, x in enumerate(base) if x]
        print(f"\n== {kind}: {falls} falls, {len(safe)} safe walks")
        for a in ARMS[1:]:
            count = lambda key: sum(W[a][i][key] >= 0 for i in safe)
            saved, hurt = (sum(x == want and y != want for x, y in zip(base, up[a])) for want in (False, True))
            print(f"{a:8s} false alarms {A.show(A.rate(count('sure'), len(safe)))}  started {count('started') / len(safe):.1%}  "
                  f"needless help {0.02 * sum(W[a][i]['helped'] for i in safe) / len(safe):.2f}s  prevented {A.show(A.rate(saved, falls))}  caused {hurt}  up {sum(up[a])}")
        quiet = {a: [W[a][i]["sure"] < 0 for i in safe] for a in ARMS}
        k = len(safe) - sum(quiet["cancel"])
        print(f"cancel: above 5%? p={binomtest(k, len(safe), 0.05, alternative='greater').pvalue:.2f}; "
              + "fewer:more false alarms than current {}:{} p={:.1e}; survival better:worse ".format(*A.paired(quiet["cancel"], quiet["current"]))
              + "  ".join("vs {} {}:{} p={:.1e}".format(b, *A.paired(up["cancel"], up[b])) for b in ("current", "early")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=11_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if not a.analyse:
        if a.out.exists():
            ap.error(f"{a.out} exists; the test is meant to run once")
        R = {arm: {k: {} for k in KINDS} for arm in ARMS}
        with Pool(a.workers, setup, maxtasksperchild=100) as pool:
            for arm, seed, kind, r in pool.imap_unordered(trial, [(x, a.seed0 + i, k) for i in range(a.n) for k in KINDS for x in ARMS], chunksize=4):
                R[arm][kind][seed] = r
        a.out.write_text(json.dumps({"seed0": a.seed0, "n": a.n, "arms": R}))
    analyse(json.loads(a.out.read_text()))


if __name__ == "__main__":
    main()
