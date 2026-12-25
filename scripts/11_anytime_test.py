"""Experiment 6: does an alarm retrained on pushes at any time fix late and repeated pushes?

    python scripts/11_anytime_test.py                 # sealed test, seeds from 4_500_000 -> results/anytime_test.json
    python scripts/11_anytime_test.py --original800   # the first test's 800 trials -> results/anytime_original800.json

Written before the retrained alarm existed. Four arms face identical walks; 12_anytime_figure.py analyses them.

Fixed in advance:
  main question     with one push 10 s later than usual, does the retrained alarm keep more walks up than the original?
                    (paired exact test, 5% level; every other comparison is descriptive)
  must not get worse   survival with the push at the usual time (paired exact test)
  must hold         false alarms in at most 5% of safe unaided walks, over the four one-push conditions together
"""
import argparse
import hashlib
import importlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2, E5 = importlib.import_module("2_rescue"), importlib.import_module("8_repeated_pushes")
from g1guard.calibration import START

ARMS = {"alone": "Walking policy alone", "original": "Fast network", "retrained": "Fast network, retrained alarm",
        "told": "Fast network, push known"}
ALARMS = {"original": "Learned (GRU)", "retrained": "Retrained"}
SINGLE = [f"late@{t}" for t in E5.LATER]
KINDS = SINGLE + ["both@0.3", "both@1.0", "both@2.5", "six", "none"]     # "none" lasts as long as "six"
FIRST_TEST = "first test"


def spans(steps):
    """Sorted step numbers -> [[start, stop), ...]"""
    s = np.asarray(steps, int)
    if not len(s):
        return []
    cut = np.flatnonzero(np.diff(s) > 1)
    return np.c_[s[np.r_[0, cut + 1]], s[np.r_[cut, len(s) - 1]] + 1].tolist()


class OpenLoop:
    """Listens to several alarms without acting on them. (Module level: a local class would keep each simulator alive.)"""

    def __init__(self, alarms):
        self.alarms, self.on = alarms, {name: [] for name in alarms}

    def __call__(self, k, obs):
        for name, alarm in self.alarms.items():
            if alarm(k, obs) and k >= START:      # every step is passed on: the forecasters have memory
                self.on[name].append(k)
        return False

    def record(self, end):
        """First alarming step or -1, and all of them as spans, before step ``end``."""
        on = {name: [k for k in ks if k < end] for name, ks in self.on.items()}
        return {name: {"first": ks[0] if ks else -1, "on": spans(ks)} for name, ks in on.items()}


def push_starts(sc):
    """First control step that can feel each push (as in the "oracle" alarm)."""
    pushes = [(sc.push_time, sc.push_impulse), *((p[0], p[2]) for p in sc.more_pushes)]
    return [int(t / 0.02) + 1 for t, impulse in pushes if impulse > 0]


def trial(job):
    from g1guard.sim import G1Sim, sample_scenario
    from g1guard.supervisor import run_supervised
    if not E2._ctx:
        E2.setup()
    arm, seed, kind = job
    sc, steps = (sample_scenario(seed), 330) if kind == FIRST_TEST else E5.scenario(seed, kind)
    signal, _, brace, lat, *rest = (E2.ARMS | E2.FAST_ARMS)[ARMS[arm]]
    if signal == "oracle" and not push_starts(sc):
        signal = None                             # E2's oracle would announce a push of strength zero
    sim, planner, modes = G1Sim(sc, E2._ctx["policy"]), E2.make_planner(ARMS[arm], seed), []
    listen = OpenLoop({name: E2.make_alarm(k, sim, sc) for name, k in ALARMS.items()}) if arm == "alone" else None
    r = run_supervised(sim, listen or E2.make_alarm(signal, sim, sc), planner, brace, lat, bool(rest and rest[0]), steps=steps,
                       on_step=lambda s, k, mode: modes.append(mode == "rescue"))
    if planner:
        planner.close()
    end = r.fall if r.fall >= 0 else steps
    out = {"fall": r.fall, "alarm": r.alarm, "rescues": [s for s, _ in spans(np.flatnonzero(modes[:end]))],
           "walked": end, "steps": steps, "pushes": push_starts(sc)}
    if listen:
        out["open"] = listen.record(end)
    return arm, seed, kind, out


def init(weights, threshold, retrained=True):
    E2.setup()
    if retrained:
        E2.load_retrained(weights, threshold)


def mismatches(rows, stored):
    """Seeds where a rerun differs from a stored result of 2_rescue.py in fall step or first alarm step."""
    return [s for s, r in rows.items() if (r["fall"], r["alarm"]) != (stored[str(s)]["fall"], stored[str(s)]["alarm"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original800", action="store_true", help="the first test's trials instead of the new conditions")
    ap.add_argument("--n", type=int, help="walks per condition (default 400; 800 with --original800)")
    ap.add_argument("--seed0", type=int, help="default 4_500_000; 400_000 with --original800")
    ap.add_argument("--weights", type=Path, default=E2.RETRAINED[0], help="retrained alarm")
    ap.add_argument("--threshold", type=Path, default=E2.RETRAINED[1], help='JSON file with "threshold" and "alpha"')
    ap.add_argument("--workers", type=int, default=4, help="about 0.5 GB of memory each")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--early", action="store_true", help="run only the arms that do not use the retrained alarm, before it exists")
    ap.add_argument("--reuse", type=Path, help="file written by --early; its arms are not run again")
    a = ap.parse_args()
    first = a.original800
    n = a.n or (800 if first else 400)
    seed0 = a.seed0 if a.seed0 is not None else (400_000 if first else 4_500_000)
    out = a.out or ROOT / "results" / ("anytime_original800.json" if first else "anytime_test.json")
    if a.early and (first or not a.out):
        ap.error("--early is for the sealed test and needs --out")
    for f in (a.weights, a.threshold):
        if not a.early and not f.exists():
            ap.error(f"{f} is missing")
    if out.exists():
        ap.error(f"{out} exists. The test is meant to run once; move the file away to run it again.")
    alarm = {"alpha": None, "threshold": None} if a.early else json.loads(a.threshold.read_text())
    arms, kinds = (["original", "retrained"], [FIRST_TEST]) if first else (list(ARMS), KINDS)
    if a.early:
        arms = ["original", "told"]
    R, t0 = {arm: {k: {} for k in kinds} for arm in arms}, time.time()
    if a.reuse:
        old = json.loads(a.reuse.read_text())
        assert (old["seed0"], old["n"]) == (seed0, n), "the reused file covers other walks"
        R |= {arm: {k: {int(s): r for s, r in rows.items()} for k, rows in by.items()} for arm, by in old["arms"].items()}
        arms = [arm for arm in arms if arm not in old["arms"]]
    jobs = [(arm, seed0 + i, kind) for i in range(n) for kind in kinds for arm in arms]
    # a fresh worker every 400 trials, so that memory cannot build up over a long run
    with Pool(a.workers, init, (a.weights, a.threshold, not a.early), maxtasksperchild=100) as pool:
        for i, (arm, seed, kind, r) in enumerate(pool.imap_unordered(trial, jobs, chunksize=4)):
            R[arm][kind][seed] = r
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    out.write_text(json.dumps({"seed0": seed0, "n": n, "alpha": alarm["alpha"], "threshold": alarm["threshold"],
                               "weights_sha256": None if a.early else hashlib.sha256(a.weights.read_bytes()).hexdigest(), "arms": R}))
    print(f"wall {time.time() - t0:.0f}s -> {out}")
    if first:
        stored = json.loads((ROOT / "results/rescue_fast.json").read_text())["arms"]["Fast network"]
        if all(str(s) in stored for s in R["original"][FIRST_TEST]):
            bad = mismatches(R["original"][FIRST_TEST], stored)
            print(f"original alarm against results/rescue_fast.json: {len(bad)} of {n} trials differ {bad[:10]}")


if __name__ == "__main__":
    main()
