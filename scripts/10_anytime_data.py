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

# For an alarm that also copes with noisy sensors and other pushes. Calibration and dev: one push at any time, one condition each.
CONDITIONS = "usual", "noisy", "brief", "high"
ROBUST = ({"train": (6_000_000, 10000, "mixed:varied"), "val": (6_100_000, 1500, "mixed:varied")}
          | {f"calib_{c}": (6_200_000 + 10_000 * i, 1500, f"single:{c}") for i, c in enumerate(CONDITIONS)}
          | {f"dev_{c}": (6_300_000 + 10_000 * i, 600, f"single:{c}") for i, c in enumerate(CONDITIONS)})
# For an alarm that measures the noise and switches: the noise levels around the switch, and noise that starts during the walk.
LEVELS = "x1.5", "x2", "onset"
MILD = ({f"calib_{c}": (6_400_000 + 10_000 * i, 1500, f"single:{c}") for i, c in enumerate(LEVELS)}
        | {f"dev_{c}": (6_430_000 + 10_000 * i, 600, f"single:{c}") for i, c in enumerate(LEVELS)})
# More kinds of noise that starts during the walk, to report only: twice the noise, and 4x noise in one group of sensors.
ONSETS = "onset x2", "onset imu", "onset joints"
# For a quick alarm that knows short, long, high and low pushes. Healthy sensors only: the switch keeps it away from noise.
PUSHES = {"train": (9_000_000, 12000, "mixed:pushes"), "val": (9_100_000, 1500, "mixed:pushes")}
SETS = {"anytime": SPLITS, "robust": ROBUST, "mild": MILD, "pushes": PUSHES,
        "sudden": {f"dev_{c}": (6_460_100 + 10_000 * i, 600, f"single:{c}") for i, c in enumerate(ONSETS)}}


def change(sc, how, seed):
    """usual | noisy: 4x noise | x1.5, x2: that much noise | onset: 4x noise from some moment on (see ONSETS) | brief: 0.02 s | long: 0.4 to 0.6 s | high: 0.35 m up | varied: a random mix of all of these; pushes: the same without noise."""
    from g1guard.sim import sample_scenario
    r = np.random.default_rng([seed, 6])
    if how == "noisy":
        return replace(sc, fault=(4.0,) * 5)
    if how.startswith("x"):
        return replace(sc, fault=(float(how[1:]),) * 5)
    if how.startswith("onset"):
        fault = {"onset": (4.0,) * 5, "onset x2": (2.0,) * 5, "onset imu": (4.0, 4.0, 1.0, 1.0, 1.0), "onset joints": (1.0, 1.0, 4.0, 4.0, 1.0)}[how]
        return replace(sc, fault=fault, fault_time=r.uniform(1.0, sc.push_time + 1.0))
    if how == "high":
        return replace(sc, push_height=0.35)
    if how in ("varied", "pushes"):
        if how == "varied" and r.random() < 0.6:
            f = sample_scenario(seed, "random_fault" if r.random() < 0.6 else "random_group")      # up to 5x, some from mid-walk
            sc = replace(sc, fault=f.fault, fault_time=f.fault_time)
        if r.random() < 0.5:
            sc = replace(sc, push_height=r.uniform(-0.2, 0.4))
        length = lambda old: old if (u := r.random()) < 0.4 else r.uniform(0.02, 0.08) if u < 0.7 else r.uniform(0.2, 0.6)
    elif how in ("brief", "long"):
        length = lambda old: 0.02 if how == "brief" else r.uniform(0.4, 0.6)
    else:
        return sc
    return replace(sc, push_duration=length(sc.push_duration), more_pushes=tuple((t, a, j, length(d)) for t, a, j, d in sc.more_pushes))


def scenario(seed, kind):
    """See base(); "kind:how" also applies change()."""
    kind, _, how = kind.partition(":")
    sc, steps, help_until = base(seed, kind)
    return change(sc, how, seed), steps, help_until


def base(seed, kind):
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
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--set", choices=SETS, default="anytime")     # each one needs a few hundred MB
    a = ap.parse_args()
    workers, prefix = a.workers, a.set
    out, t0 = ROOT / "results" / "cache", time.time()
    out.mkdir(parents=True, exist_ok=True)
    keys = "obs", "valid", "fall", "steps", "last_push"
    with Pool(workers, maxtasksperchild=20) as pool:        # fresh processes now and then keep memory flat
        for name, (seed0, n, kind) in SETS[prefix].items():
            if (out / f"{prefix}_{name}.npz").exists():
                continue
            parts = [out / f"part_{prefix}_{name}_{i}.npz" for i in range(0, n, PART)]       # an interrupted run resumes here
            for i, part in zip(range(0, n, PART), parts):
                if not part.exists():
                    rows = pool.map(walk, [(seed0 + k, kind) for k in range(i, min(i + PART, n))], chunksize=10)
                    np.savez(part.with_suffix(".tmp.npz"), **{k: np.array(v) for k, v in zip(keys, zip(*rows))})
                    part.with_suffix(".tmp.npz").replace(part)
                    print(f"{part.stem}  {time.time() - t0:.0f}s", flush=True)
            D = {k: np.concatenate([np.load(q)[k] for q in parts]) for k in keys}
            np.savez(out / f"{prefix}_{name}.npz", **D, seed0=seed0)
            for q in parts:
                q.unlink()
            print(f"{name}: {n} walks, {np.mean(D['fall'] >= 0):.0%} fall, {D['valid'][:, 0].mean():.0%} never helped", flush=True)


if __name__ == "__main__":
    main()
