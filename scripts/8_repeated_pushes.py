"""Experiment 5: several pushes in one walk. Nothing is retrained or retuned.

    pairs      two pushes, 0.3 to 4 s apart, and each of the two alone
    endurance  six pushes, one every 2.5 s, and equally long walks without any push
    timing     one push, 0 to 10 s later than in training; also pairs and six pushes; with the alarm told of every push
"""
import argparse
import importlib
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2 = importlib.import_module("2_rescue")

ARMS = ["Walking policy alone", "Learned + rescue, delay predicted", "Fast network"]
GAPS = (0.3, 0.6, 1.0, 2.0, 4.0)
LATER = (0.0, 2.5, 5.0, 10.0)            # seconds added to the usual 2.5-3.3 s
N_PUSH, EVERY, SETTLE = 6, 2.5, 3.3      # SETTLE: seconds simulated after the last push starts, as in the other experiments
SEED0 = {"pairs": 3_000_000, "endurance": 3_100_000, "timing": 3_200_000}


def extra_pushes(seed, n):
    """(direction, impulse, duration) for later pushes, drawn from the same ranges as the first."""
    r = np.random.default_rng([seed, 4])
    return [(r.uniform(-np.pi, np.pi), r.uniform(10.0, 70.0), r.uniform(0.08, 0.2)) for _ in range(n)]


def scenario(seed, kind):
    """kind: first | second@gap | both@gap | late@delay | six | none"""
    from g1guard.sim import sample_scenario
    sc, (name, _, gap) = sample_scenario(seed), kind.partition("@")
    if name in ("six", "none"):
        later = tuple((sc.push_time + EVERY * (i + 1), *p) for i, p in enumerate(extra_pushes(seed, N_PUSH - 1)))
        end = later[-1][0]
        sc = replace(sc, more_pushes=later) if name == "six" else replace(sc, push_impulse=0.0)
    elif name in ("first", "late"):
        sc = replace(sc, push_time=sc.push_time + float(gap or 0))
        end = sc.push_time
    else:
        second = (sc.push_time + float(gap), *extra_pushes(seed, 1)[0])
        end = second[0]
        sc = replace(sc, more_pushes=(second,), **({"push_impulse": 0.0} if name == "second" else {}))
    return sc, int(round((end + SETTLE) / 0.02))


def trial(job):
    from g1guard.sim import G1Sim
    from g1guard.supervisor import run_supervised
    if not E2._ctx:
        E2.setup()
    arm, seed, kind = job
    sc, steps = scenario(seed, kind)
    alarm, _, brace, lat, *rest = (E2.ARMS | E2.FAST_ARMS)[arm]
    sim, planner, modes = G1Sim(sc, E2._ctx["policy"]), E2.make_planner(arm, seed), []
    r = run_supervised(sim, E2.make_alarm(alarm, sim, sc), planner, brace, lat, bool(rest and rest[0]), steps=steps,
                       on_step=lambda s, k, mode: modes.append(mode == "rescue"))
    if planner:
        planner.close()
    on = np.array(modes[:r.fall if r.fall >= 0 else steps])
    starts = np.flatnonzero(np.diff(np.r_[0, on.astype(int)]) == 1)
    return arm, seed, kind, {"fall": r.fall, "rescues": starts.tolist(), "rescue_share": float(on.mean()), "steps": steps}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["pairs", "endurance", "timing"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed0", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    seed0 = SEED0[a.study] if a.seed0 is None else a.seed0
    kinds = {"pairs": ["first"] + [f"{k}@{g}" for g in GAPS for k in ("second", "both")], "endurance": ["six", "none"],
             "timing": [f"late@{t}" for t in LATER] + ["both@2.5", "six"]}[a.study]
    arms = ["Walking policy alone", "Fast network", "Fast network, push known"] if a.study == "timing" else ARMS
    jobs = [(arm, seed0 + i, kind) for i in range(a.n) for kind in kinds for arm in arms]
    R, t0 = {arm: {k: {} for k in kinds} for arm in arms}, time.time()
    with Pool(12) as pool:
        for i, (arm, seed, kind, r) in enumerate(pool.imap_unordered(trial, jobs, chunksize=4)):
            R[arm][kind][seed] = r
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / (a.out or f"repeated_{a.study}.json")
    out.write_text(json.dumps({"seed0": seed0, "n": a.n, "arms": R}))
    print(f"wall {time.time() - t0:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()
