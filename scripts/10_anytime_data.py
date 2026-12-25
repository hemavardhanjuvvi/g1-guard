"""Training and calibration walks for an alarm that must work at any time, and after earlier pushes.

    python scripts/10_anytime_data.py            # writes results/cache/anytime_*.npz (finished splits are kept)

The original forecaster only saw one push, 2.5 to 3.3 s into each walk, and learned when to expect it.
"""
import argparse
import importlib
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2 = importlib.import_module("2_rescue")

PART = 250
STEPS, SETTLE = 830, 3.3                 # up to 16.6 s; every walk goes on 3.3 s after its last push
# split: (first seed, walks, kind). Final tests use seeds from 4_500_000, which nothing here touches.
SPLITS = {"train": (4_000_000, 9000, "mixed"), "val": (4_100_000, 1200, "mixed"),
          "calib": (4_200_000, 2500, "single"), "dev": (4_300_000, 1500, "single"), "dev_mixed": (4_400_000, 1000, "mixed")}


def scenario(seed, kind):
    """single: one push at any time from 1.5 to 13.2 s. mixed: 0 to 4 pushes; some walks are helped by the rescue until just before
    the last push, so that the alarm also learns what a robot looks like after it has been rescued.
    Returns (scenario, steps, step at which help stops or 0)."""
    from g1guard.sim import sample_scenario
    sc, r = sample_scenario(seed), np.random.default_rng([seed, 5])
    if kind == "single":
        sc = replace(sc, push_time=r.uniform(1.5, 13.2))
        return sc, int((sc.push_time + SETTLE) / 0.02), 0
    n = r.choice(5, p=[0.08, 0.42, 0.25, 0.15, 0.10])
    if n == 0:
        return replace(sc, push_impulse=0.0), int(r.integers(330, STEPS)), 0
    t = [r.uniform(1.2, 13.2)] if n == 1 else [r.uniform(1.2, 6.0)]
    while len(t) < n and t[-1] < 13.2 - 0.3:
        t.append(min(13.2, t[-1] + r.uniform(0.3, 4.0)))
    more = tuple((ti, r.uniform(-np.pi, np.pi), r.uniform(10.0, 70.0), r.uniform(0.08, 0.2)) for ti in t[1:])
    help_until = max(0, int((t[-1] - r.uniform(0.0, 1.5)) / 0.02)) if len(t) > 1 and r.random() < 0.7 else 0
    return replace(sc, push_time=t[0], more_pushes=more), int((t[-1] + SETTLE) / 0.02), help_until


def walk(job):
    """Returns obs [STEPS,47], valid [STEPS], fall step or -1, steps, time of the last push.

    ``valid`` marks steps whose label is known. Once a rescue has begun, whether the robot would have fallen
    unaided is unknown for every step up to the end of that rescue, so those steps are not valid.
    """
    from g1guard.sim import G1Sim
    from g1guard.supervisor import run_supervised
    if not E2._ctx:
        E2.setup()
    seed, kind = job
    sc, steps, help_until = scenario(seed, kind)
    sim, seen, modes = G1Sim(sc, E2._ctx["policy"]), [], []
    base = E2.make_alarm("oracle", sim, sc)

    def alarm(k, o):
        seen.append(o.copy())
        return k < help_until and base(k, o)

    r = run_supervised(sim, alarm, E2.make_planner("Fast network", seed) if help_until else None, steps=steps,
                       on_step=lambda s, k, m: modes.append(m != "walk"))
    end = r.fall if r.fall >= 0 else steps
    O, V = np.zeros((STEPS, 47), np.float16), np.zeros(STEPS, bool)
    O[:end] = np.array(seen[:end])
    helped = np.flatnonzero(modes[:end])
    V[(helped[-1] + 1 if len(helped) else 0):end] = True
    return O, V, r.fall, steps, max(sc.push_time, *(p[0] for p in sc.more_pushes), 0.0) if sc.push_impulse else -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)     # each one needs a few hundred MB
    workers = ap.parse_args().workers
    out, t0 = ROOT / "results" / "cache", time.time()
    out.mkdir(parents=True, exist_ok=True)
    keys = "obs", "valid", "fall", "steps", "last_push"
    with Pool(workers, maxtasksperchild=20) as pool:        # fresh processes now and then keep memory flat
        for name, (seed0, n, kind) in SPLITS.items():
            if (out / f"anytime_{name}.npz").exists():
                continue
            parts = [out / f"part_{name}_{i}.npz" for i in range(0, n, PART)]       # an interrupted run resumes here
            for i, part in zip(range(0, n, PART), parts):
                if not part.exists():
                    rows = pool.map(walk, [(seed0 + k, kind) for k in range(i, min(i + PART, n))], chunksize=10)
                    np.savez(part.with_suffix(".tmp.npz"), **{k: np.array(v) for k, v in zip(keys, zip(*rows))})
                    part.with_suffix(".tmp.npz").replace(part)
                    print(f"{part.stem}  {time.time() - t0:.0f}s", flush=True)
            D = {k: np.concatenate([np.load(q)[k] for q in parts]) for k in keys}
            np.savez(out / f"anytime_{name}.npz", **D, seed0=seed0)
            for q in parts:
                q.unlink()
            print(f"{name}: {n} walks, {np.mean(D['fall'] >= 0):.0%} fall, {D['valid'][:, 0].mean():.0%} never helped", flush=True)


if __name__ == "__main__":
    main()
