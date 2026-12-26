"""Retrain the quick alarm of the switch on short, long, high and low pushes, and compare it with the any-time one.

    python scripts/10_anytime_data.py --set pushes
    python scripts/17_odd_pushes.py             # trains 3 networks (kept in results/cache/trainer_pushes), then the comparison
    ... --hold      # must the alarm hold for a few steps?
    ... --switch    # the whole switch with the retrained alarm, in every condition
    ... --freeze    # the two chosen ones -> results/switch_early.json, results/switch_strict.json, results/forecaster_pushes.pt

val = early stopping, calib = thresholds, dev = report. Healthy sensors.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from g1guard import calibration as C
from g1guard import sensor_health as H

T, E10, E14 = (importlib.import_module(m) for m in ("11a_train_anytime", "10_anytime_data", "14_noise_threshold"))
KEEP, RECIPE, SEEDS, HEALTHY = ROOT / "results/cache/odd_pushes", "scratch, push labels, focus", 3, ("usual", "brief", "high")


def train():
    T.SET, T.WORK = "pushes", T.CACHE / "trainer_pushes"
    T.WORK.mkdir(exist_ok=True)
    runs = T.train_missing([(RECIPE, k) for k in range(SEEDS)], 14)
    print("val delay", {k: round(m["delay"], 3) for (_, k), m in runs.items()})
    nets = {f"p{k}": T.network(T.saved(RECIPE, k)) for k in range(SEEDS)}
    T.WORK = T.CACHE / "trainer_robust"          # where the maps of the older walks are
    return nets


def prepare(split, nets):
    """As in 14_noise_threshold, plus the scores of the new networks."""
    d, path = E14.prepare(split, None), KEEP / f"{split}.npz"
    if not path.exists():
        T.SET = E14.which(split)
        walks = T.load(split)
        np.savez(path, **{k: T.scores(n, walks) for k, n in nets.items()})
    with np.load(path) as f:
        d |= {k: f[k] for k in f}
    d["pushes mean"] = sum(d[f"p{k}"] for k in range(SEEDS)) / SEEDS
    return d


def held(s, w):
    """The lowest score of the last w steps: above the threshold only once the alarm has held that long."""
    out = np.full_like(s, -np.inf)
    out[:, w - 1:] = np.lib.stride_tricks.sliding_window_view(s, w, axis=1).min(-1)
    return out


def holding(D):
    """Must the alarm hold for a few steps? The score of a short push jumps, then settles."""
    d = D["dev_brief"]
    ok = np.flatnonzero(d["unaided"] & (d["last"] >= 60) & (d["end"] > d["last"] + 40))
    for name in ("any-time", "pushes mean"):
        for label, g in (("safe", ok[d["fall"][ok] < 0]), ("falls", ok[d["fall"][ok] >= 0])):
            print(name, "brief,", label, "median score 0, 2, 4 ... steps after the push",
                  [round(float(np.median(d[name][g, d["last"][g] + k])), 1) for k in range(0, 22, 2)])
    for name in ("any-time", "mean", "pushes mean"):
        for w in (1, 3, 5, 7, 10):
            S = {k: held(d[name], w) for k, d in D.items()}
            tau = {c: C.conformal_threshold(T.safe_peaks(S[f"calib_{c}"], D[f"calib_{c}"]), 0.05) for c in HEALTHY}
            for upto in (2, 3):
                t = max(tau[c] for c in HEALTHY[:upto])
                r = {c: T.report(S[f"dev_{c}"], D[f"dev_{c}"], t)["all"] for c in HEALTHY}
                print(f"{name:12s} hold {w:2d} {'+'.join(HEALTHY[:upto]):17s} {t:5.2f} " + "  ".join(
                    f"{c} {x['false_alarm']:5.1%} {x['warned_300ms']:4.0%} {x['median_delay_s']:.2f}s" for c, x in r.items()), flush=True)


STEADY = "usual", "x1.5", "x2", "noisy", "onset"
GUARANTEES = {"short": (*STEADY, "brief"), "short+high": (*STEADY, "brief", "high")}


def switched(D, hold_quick, hold_steady, guarantee):
    """Scores of the whole switch with the retrained quick alarm, and its settings. Each alarm gets the offset that its own
    conditions need; the threshold is then the largest over all guaranteed conditions."""
    c = json.loads((ROOT / "results/switch_sudden.json").read_text())
    shift = H.ThresholdShift(c["anchors"], c["shifts"], c["gate"])
    limit = [np.inf if x is None else x for x in c["sudden"]]
    peak = lambda S, n: C.conformal_threshold(T.safe_peaks(S[f"calib_{n}"], D[f"calib_{n}"]), 0.05)
    quick = {k: held(d["pushes mean"], hold_quick) for k, d in D.items()}
    steady = {k: held(E14.adjusted(d, "mean", shift), hold_steady) for k, d in D.items()}
    c["quick_offset"] = max(peak(quick, n) for n in GUARANTEES[guarantee] if n in HEALTHY)
    c["steady_offset"] = peak(steady, "noisy")
    S = {k: np.where((d["z"] < np.array(c["gate"])).all(-1) & (E14.residuals(k) < limit).all(-1),
                     quick[k] - c["quick_offset"], steady[k] - c["steady_offset"]) for k, d in D.items()}
    tau = {n: peak(S, n) for n in (*STEADY, "brief", "high")}
    c |= {"hold_quick": hold_quick, "hold_steady": hold_steady, "calibrated": GUARANTEES[guarantee], "thresholds": tau,
          "threshold": max(tau[n] for n in GUARANTEES[guarantee])}
    c["dev"] = {k[4:]: T.report(S[k], D[k], c["threshold"])["all"] for k in D if k.startswith("dev")}
    return S, c


def switches(D):
    for g in GUARANTEES:
        for hq, hs in ((1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (3, 3)):
            _, c = switched(D, hq, hs, g)
            print(f"{g:10s} hold {hq} {hs}  t {c['threshold']:.2f} from {max(c['calibrated'], key=c['thresholds'].get):6s}" + "  ".join(
                f"{n} {x['false_alarm']:.1%} {x['warned_300ms']:.0%} {x['median_delay_s']:.2f}s" for n, x in c["dev"].items()), flush=True)


def freeze(D, nets):
    old = torch.load(ROOT / "results/forecaster_switch.pt")
    torch.save({k: old[k] for k in ("s0", "s1", "s2")} | {k: n.state_dict() for k, n in nets.items()}, ROOT / "results/forecaster_pushes.pt")
    for name, hold, g in (("early", 3, "short"), ("strict", 2, "short+high")):
        S, c = switched(D, hold, 1, g)
        c |= {"networks": "forecaster_pushes.pt", "quick": list(nets)}
        (ROOT / f"results/switch_{name}.json").write_text(json.dumps(c, indent=1))
        print(name, "threshold", round(c["threshold"], 3), {n: round(t, 2) for n, t in c["thresholds"].items()})
        for split in ("dev_usual", "dev_onset", "dev_brief"):
            E14.check(S[split], D[split], split, settings=f"switch_{name}.json")


def main():
    torch.set_num_threads(4)
    KEEP.mkdir(exist_ok=True)
    nets = train()
    if "--switch" in sys.argv or "--freeze" in sys.argv:
        D = {f"{a}_{c}": prepare(f"{a}_{c}", nets) for a in ("calib", "dev") for c in (*STEADY, "brief", "high")}
        return freeze(D, nets) if "--freeze" in sys.argv else switches(D)
    D = {f"{a}_{c}": prepare(f"{a}_{c}", nets) for a in ("calib", "dev") for c in HEALTHY}
    if "--hold" in sys.argv:
        return holding(D)
    for name in ("any-time", "s", "mean", *nets, "pushes mean"):
        tau = {c: C.conformal_threshold(T.safe_peaks(D[f"calib_{c}"][name], D[f"calib_{c}"]), 0.05) for c in HEALTHY}
        print(name, "thresholds", {c: round(t, 2) for c, t in tau.items()})
        for upto in range(1, 4):
            t = max(tau[c] for c in HEALTHY[:upto])
            r = {c: T.report(D[f"dev_{c}"][name], D[f"dev_{c}"], t)["all"] for c in HEALTHY}
            print(f"   {'+'.join(HEALTHY[:upto]):18s}" + "  ".join(
                f"{c} {x['false_alarm']:5.1%} {x['warned_300ms']:4.0%} {x['median_delay_s']:.2f}s" for c, x in r.items()), flush=True)


if __name__ == "__main__":
    main()
