"""Experiment 3: keep the false-alarm rate when sensors degrade.

    python scripts/5_sensor_faults.py generate   # simulate every split (slow)
    python scripts/5_sensor_faults.py evaluate   # fit the threshold shift, calibrate, test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from g1guard import calibration as C
from g1guard import forecaster as F
from g1guard import sensor_health as H
from g1guard.data import generate
from g1guard.sim import sample_scenario

ALPHA, CACHE = 0.05, ROOT / "results" / "cache"
CALIBRATED = ["none", "all_x2", "all_x4", "imu_x4", "encoders_x4", "all_x4_midwalk"]
UNSEEN = ["all_x3", "gyro_x4", "all_x3_midwalk", "all_x6", "tilt_bias"]
# (condition, first seed, trials). Every block is disjoint from each other and from experiments 1 and 2.
FIT = [("random_fault", 1_000_000, 5000), ("random_group", 1_020_000, 5000), ("none", 1_010_000, 1000)]
CALIB = [(c, 1_100_000 + 10_000 * i, 1500) for i, c in enumerate(CALIBRATED)]
DEV = [(c, 1_300_000 + 10_000 * i, 2000) for i, c in enumerate(CALIBRATED + UNSEEN)]   # first attempt was judged here
TEST = [(c, 1_600_000 + 10_000 * i, 2000) for i, c in enumerate(CALIBRATED + UNSEEN)]


def load_net():
    net = F.GRUForecaster()
    net.load_state_dict(torch.load(ROOT / "results" / "forecaster.pt"))
    return net.eval()


def make(blocks):
    net, t0 = load_net(), time.time()
    CACHE.mkdir(exist_ok=True, parents=True)
    for cond, seed0, n in blocks:
        path = CACHE / f"{seed0}_{cond}.npz"
        if path.exists():
            continue
        d = generate(seed0, n, cond)
        push = np.array([sample_scenario(seed0 + i, cond).push_time for i in range(n)])
        np.savez(path, gru=F.score_gru(net, d), tilt=F.score_tilt(d), capture=F.score_capture(d),
                 z=H.noise_level(d["obs"]).astype(np.float32), fall=d["fall"], push=push)
        print(f"{cond:16s} {n} trials, {(d['fall'] >= 0).mean():.0%} fall, {time.time() - t0:.0f}s", flush=True)


def load(block):
    cond, seed0, _ = block
    return dict(np.load(CACHE / f"{seed0}_{cond}.npz"))


def warned(scores, d, tau):
    """Falls whose first alarm came after the push and at least 0.3 s before the fall."""
    fell = d["fall"] >= 0
    al, f, push = C.first_alarm(scores, tau)[fell], d["fall"][fell], d["push"][fell] / 0.02
    return (al >= push) & (f - al >= 15)


def evaluate():
    fit, cal, te = ([load(b) for b in blocks] for blocks in (FIT, CALIB, TEST))
    cat = lambda k: np.concatenate([d[k] for d in fit])
    constant = np.concatenate([[sample_scenario(s0 + i, c).fault_time == 0 for i in range(n)] for c, s0, n in FIT])
    use = (cat("fall") < 0) & constant
    levels = np.median(cat("z")[use][:, C.START:], 1)
    fixed = json.loads((ROOT / "results/forecast.json").read_text())["methods"]
    limit = np.max([np.nanquantile(d["z"][d["fall"] < 0], 0.999, axis=(0, 1)) for d in cal], 0)
    out = {"alpha": ALPHA, "calibrated": CALIBRATED, "unseen": UNSEEN, "methods": {}, "flagged": {}}
    for name, key in (("Learned (GRU)", "gru"), ("Capture point", "capture"), ("Tilt", "tilt")):
        shift = H.fit_shift(C.peak_scores(cat(key), cat("fall"))[use], levels, limit, ALPHA)
        raw, adj = (lambda d: d[key]), (lambda d: shift.adjust(d[key], d["z"]))
        peaks = lambda fn, d: C.peak_scores(fn(d), d["fall"])[d["fall"] < 0]
        tau = {"Fixed": fixed[name]["0.05"]["threshold"],
               "Fixed, worst case": H.worst_case_threshold([peaks(raw, d) for d in cal], ALPHA),
               "Adaptive": H.worst_case_threshold([peaks(adj, d) for d in cal], ALPHA)}
        if key == "gru":
            np.savez(ROOT / "results/adaptive_alarm.npz", anchors=shift.anchors, shifts=shift.shifts,
                     limit=limit, threshold=tau["Adaptive"], worst_case=tau["Fixed, worst case"])
            for (c, _, _), d in zip(TEST, te):
                safe = d["fall"] < 0
                out["flagged"][c] = float(((~shift.in_range(d["z"][safe])).mean(1) > 0.5).mean())
        res = out["methods"][name] = {"threshold": tau, "conditions": {}}
        print(f"\n{name}", {k: round(v, 2) for k, v in tau.items()})
        for (c, _, _), d in zip(TEST, te):
            row, W = {}, {}
            for arm, t in tau.items():
                sc = (adj if arm == "Adaptive" else raw)(d)
                fa = int((C.first_alarm(sc, t)[d["fall"] < 0] >= 0).sum()); n = int((d["fall"] < 0).sum())
                W[arm] = warned(sc, d, t); w = int(W[arm].sum()); m = len(W[arm])
                row[arm] = {"false_alarm": fa / n, "false_alarm_ci": C.binomial_ci(fa, n), "n_safe": n,
                            "warned": w / m, "warned_ci": C.binomial_ci(w, m), "n_falls": m}
            x, y = W["Adaptive"], W["Fixed, worst case"]
            row["adaptive_only"], row["worst_case_only"] = int((x & ~y).sum()), int((~x & y).sum())
            res["conditions"][c] = row
            print(f"  {c:15s}" + "   ".join(f"{a}: FA {100*r['false_alarm']:4.1f} warned {100*r['warned']:3.0f}" for a, r in row.items() if isinstance(r, dict))
                  + f"   flagged {100*out['flagged'][c]:.0f}%")
    (ROOT / "results/sensor_faults.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["generate", "evaluate"])
    if ap.parse_args().step == "generate":
        make(FIT + CALIB + TEST)
    else:
        missing = [c for c, s0, _ in FIT + CALIB + TEST if not (CACHE / f"{s0}_{c}.npz").exists()]
        if missing:
            sys.exit(f"Missing simulated trials for {missing}. Run the 'generate' step first.")
        evaluate()
