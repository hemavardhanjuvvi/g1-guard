"""Experiment 1: generate trials, train the forecaster, calibrate, test, stress under shift."""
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
from g1guard.data import generate

# Disjoint seed blocks. Seeds below 100_000 were used while developing the rescue planner.
SPLITS = {"train": (100_000, 6000), "val": (200_000, 1000), "calib": (300_000, 2000), "test": (400_000, 3000)}
SHIFTS = {"payload": 500_000, "slippery": 600_000, "noisy": 700_000}
ALPHAS = (0.01, 0.05, 0.1)


def main():
    t0 = time.time()
    D = {k: generate(*v) for k, v in SPLITS.items()}
    S = {k: generate(v, 2000, k) for k, v in SHIFTS.items()}
    print(f"generated in {time.time() - t0:.0f}s;", {k: f"{(d['fall'] >= 0).mean():.0%} fall" for k, d in {**D, **S}.items()})

    torch.set_num_threads(8)
    net = F.train(D["train"], D["val"])
    torch.save(net.state_dict(), ROOT / "results" / "forecaster.pt")

    methods = {"Learned (GRU)": lambda d: F.score_gru(net, d), "Capture point": F.score_capture,
               "Tilt + rate": F.score_tilt_rate, "Tilt": F.score_tilt}
    out = {"methods": {}, "shift": {}, "thresholds": {}, "fall_rate": {k: float((d["fall"] >= 0).mean()) for k, d in {**D, **S}.items()}}
    for name, fn in methods.items():
        cal, te = fn(D["calib"]), fn(D["test"])
        safe = C.peak_scores(cal, D["calib"]["fall"])[D["calib"]["fall"] < 0]
        out["methods"][name] = {}
        for a in ALPHAS:
            tau = C.conformal_threshold(safe, a)
            r = C.evaluate(te, D["test"]["fall"], tau) | {"threshold": tau}
            out["methods"][name][str(a)] = r
            print(f"{name:14s} a={a:<5} FA={r['false_alarm']:.3f} detected={r['detected']:.3f} >=0.3s={r['detected_300ms']:.3f} lead={r['median_lead_s']:.2f}s")
        # How each alarm behaves when the world changes, before and after recalibration on the spot.
        a, tau = 0.05, out["methods"][name]["0.05"]["threshold"]
        out["shift"][name] = {}
        for sname, d in S.items():
            sc, f = fn(d), d["fall"]
            half = np.arange(len(f)) < 1000
            pool = C.peak_scores(sc[half], f[half])[f[half] < 0]
            r = {"before": C.evaluate(sc[~half], f[~half], tau)}
            r["n_recal"] = min(100, len(pool))
            r["after"] = C.evaluate(sc[~half], f[~half], C.conformal_threshold(pool[:100], a))
            out["shift"][name][sname] = r
            print(f"   {sname:9s} FA {r['before']['false_alarm']:.3f} -> {r['after']['false_alarm']:.3f}  detected {r['before']['detected']:.3f} -> {r['after']['detected']:.3f}")
    (ROOT / "results" / "forecast.json").write_text(json.dumps(out, indent=1))
    te = D["test"]
    np.savez_compressed(ROOT / "results" / "test_scores.npz", fall=te["fall"], seed0=te["seed0"],
                        **{n: fn(te).astype(np.float16) for n, fn in (("gru", methods["Learned (GRU)"]), ("tilt", F.score_tilt), ("capture", F.score_capture))})


if __name__ == "__main__":
    main()
