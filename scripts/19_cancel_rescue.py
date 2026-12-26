"""Start the rescue at the first sign, cancel it if the alarm settles: designs compared on development walks.

    python scripts/19_cancel_rescue.py --arms current early m0-q5-t25 ... --kinds usual brief --n 300

mM-qQ-tT: start when the current switch comes within M of alarming, cancel after Q quiet steps or T steps without confirmation
by the early switch. "-never" at the end: nothing is ever confirmed. --calibrate DESIGN sets the confirmation threshold on
unaided-safe walks under that rule and writes results/cancel.json. Results are kept in results/cache/cancel.json, so arms can be added.
"""
import argparse
import importlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2, E10 = (importlib.import_module(m) for m in ("2_rescue", "10_anytime_data"))
KEEP, LOAD = ROOT / "results/cache/cancel.json", {}


def setup():
    from g1guard.sensor_health import load_switch
    E2.setup()
    LOAD.update(current=load_switch(ROOT / "results", "switch_sudden.json"), early=load_switch(ROOT / "results", "switch_early.json"))


def seed0(kind, split="dev"):
    return (E10.ROBUST | E10.MILD)[f"{split}_{kind}"][0]


def design(arm):
    """'m0.5-q5-t25' or 'm0.5-q5-t25-never' (nothing is ever confirmed) -> margin, quiet, longest, threshold."""
    p = arm.split("-")
    return float(p[0][1:]), int(p[1][1:]), int(p[2][1:]), np.inf if p[-1] == "never" else None


def run(arm, sc, steps, seed, threshold=None):
    from g1guard.sensor_health import TwoStageAlarm
    from g1guard.sim import G1Sim
    from g1guard.supervisor import run_supervised
    if arm in LOAD:
        alarm, tentative = LOAD[arm](), None
    else:
        margin, quiet, longest, never = design(arm)
        alarm, tentative = TwoStageAlarm(LOAD["current"](), LOAD["early"](), margin, never or threshold), (longest, quiet)
    sim, peak = G1Sim(sc, E2._ctx["policy"]), [0.0, False]

    def listen(k, o):                         # the peak counts up to a fall, like the alarm itself
        level = alarm(k, o)
        peak[1] |= sim.is_fallen()
        if not peak[1]:
            peak[0] = float(getattr(alarm, "peak", 0.0))
        return level

    r = run_supervised(sim, listen, E2.make_planner("Fast network", seed), steps=steps, tentative=tentative)
    return {"fall": r.fall, "alarm": r.alarm, "sure": r.confirmed if tentative else r.alarm, "cancelled": r.cancelled, "helped": r.helped,
            "peak": peak[0]}


def trial(job):
    arm, kind, seed = job
    sc, steps, _ = E10.scenario(seed, "single:" + kind)
    return arm, kind, seed, run(arm, sc, steps, seed)


def unaided(kind, split="dev"):
    name = f"{'robust' if kind in E10.CONDITIONS else 'mild'}_{split}_{kind}"
    with np.load(ROOT / f"results/cache/{name}.npz") as f:
        return f["fall"] < 0


def table(R, arms, kinds):
    A = importlib.import_module("12_anytime_figure")
    for kind in kinds:
        safe = unaided(kind)
        ids = sorted(set.intersection(*(set(R.get(f"{a}|{kind}", {})) for a in arms)), key=int)
        base = np.array([safe[int(s) - seed0(kind)] for s in ids])
        up = {a: np.array([R[f"{a}|{kind}"][s]["fall"] < 0 for s in ids]) for a in arms}
        print(f"\n== {kind}: {(~base).sum()} falls, {base.sum()} safe walks")
        for a in arms:
            r = [R[f"{a}|{kind}"][s] for s in ids]
            on = lambda key: np.mean([x[key] >= 0 for x, b in zip(r, base) if b])
            print(f"{a:16s} safe: started {on('alarm'):5.1%} confirmed {on('sure'):5.1%} helped {0.02 * np.mean([x['helped'] for x, b in zip(r, base) if b]):.2f}s "
                  f"caused {(base & ~up[a]).sum()}  prevented {(~base & up[a]).sum() / (~base).sum():.1%}  up {up[a].mean():.1%}  "
                  + "  ".join("vs {} {}:{} p={:.2g}".format(b, *A.paired(up[a], up[b])) for b in arms[:2] if b != a), flush=True)


CALIBRATED = "usual", "x1.5", "x2", "noisy", "onset", "brief"


def calibrate(arm, workers):
    from g1guard.calibration import conformal_threshold
    peaks = {}
    with Pool(workers, setup, maxtasksperchild=100) as pool:
        for kind in CALIBRATED:
            jobs = [(arm + "-never", kind, seed0(kind, "calib") + int(i)) for i in np.flatnonzero(unaided(kind, "calib"))]
            peaks[kind] = [r["peak"] for _, _, _, r in pool.imap_unordered(trial, jobs, chunksize=8)]
            print(kind, len(jobs), "safe walks, threshold", round(conformal_threshold(np.array(peaks[kind]), 0.05), 3), flush=True)
    tau = {k: float(conformal_threshold(np.array(p), 0.05)) for k, p in peaks.items()}
    margin, quiet, longest, _ = design(arm)
    (ROOT / "results/cancel.json").write_text(json.dumps({"early": "switch_sudden.json", "sure": "switch_early.json", "margin": margin, "quiet": quiet,
                                                          "longest": longest, "thresholds": tau, "threshold": max(tau.values())}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["current", "early", "m0-q5-t25"])
    ap.add_argument("--kinds", nargs="+", default=["usual", "brief"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate")
    a = ap.parse_args()
    if a.calibrate:
        return calibrate(a.calibrate, a.workers)
    R = json.loads(KEEP.read_text()) if KEEP.exists() else {}
    jobs = [(x, k, seed0(k) + i) for i in range(a.n) for k in a.kinds for x in a.arms if str(seed0(k) + i) not in R.get(f"{x}|{k}", {})]
    if jobs:
        with Pool(a.workers, setup, maxtasksperchild=100) as pool:
            for arm, kind, seed, r in pool.imap_unordered(trial, jobs, chunksize=4):
                R.setdefault(f"{arm}|{kind}", {})[str(seed)] = r
        KEEP.write_text(json.dumps(R))
    table(R, a.arms, a.kinds)


if __name__ == "__main__":
    main()
