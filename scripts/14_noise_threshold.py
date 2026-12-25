"""Let the alarm's threshold follow the measured sensor noise: compare designs on the development walks.

    python scripts/14_noise_threshold.py        # needs results/cache/robust_*.npz and the networks of 11a_train_anytime.py

val = how the threshold follows the noise, calib = the constant that gives the 5%, dev = report. No new walks are simulated.
    ... --gates     # two alarms and a switch: where to switch. Needs results/cache/mild_*.npz too (10_anytime_data.py --set mild)
    ... --freeze    # the chosen one -> results/switch.json, results/forecaster_switch.pt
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

T, E10 = importlib.import_module("11a_train_anytime"), importlib.import_module("10_anytime_data")
RATIO = 1.35                              # switch when any channel is this many times noisier than normal
KEEP = ROOT / "results/cache/noise_threshold"
GUARANTEES = {"usual+noisy": ("usual", "noisy"), "+brief": ("usual", "noisy", "brief"), "+high": ("usual", "noisy", "brief", "high")}


def networks():
    R = ROOT / "results"
    out = {f"s{k}": T.network(T.saved("scratch, push labels, focus", k)) for k in range(3)}
    return out | {"any-time": T.network(R / "forecaster_anytime.pt")}


def prepare(split, nets):
    """Walks with the noise level at every step and the score of every network, cached."""
    T.SET = "mild" if split.split("_")[-1] in E10.LEVELS else "robust"
    d, path = T.load(split), KEEP / f"{split}.npz"
    if not path.exists():
        n = len(d["fall"])
        z = np.concatenate([H.noise_level(d["obs"][i:i + 50].astype(np.float32)) for i in range(0, n, 50)])
        np.savez(path, z=z, **{k: T.scores(net, d) for k, net in nets.items()})
    with np.load(path) as f:
        d |= {k: f[k] for k in f}
    d["z"][~np.isfinite(d["z"])] = np.nan
    d["mean"] = (d["s0"] + d["s1"] + d["s2"]) / 3
    d["s"] = d["s2"]
    del d["obs"]
    return d


def fit_shift(d, name, limit):
    """Highest score of each safe validation walk against the noise measured at that moment."""
    s = d[name].copy()
    s[:, :C.START] = -np.inf
    s[np.isnan(d["z"]).any(-1)] = -np.inf
    ok = np.flatnonzero(d["unaided"] & (d["fall"] < 0) & np.isfinite(s.max(1)))
    at = s[ok].argmax(1)
    return H.fit_shift(s[ok, at], d["z"][ok, at], limit)


def adjusted(d, name, shift):
    return np.concatenate([shift.adjust(d[name][i:i + 50], d["z"][i:i + 50]) for i in range(0, len(d["z"]), 50)]).astype(np.float32)


def check(batch, d, split, walks=5):
    """The version that runs on the robot must agree with this one at every step."""
    T.SET = "mild" if split.split("_")[-1] in E10.LEVELS else "robust"
    build, off, switched, obs = H.load_switch(ROOT / "results"), 0.0, 0, T.load(split)["obs"]
    for i in range(walks):
        alarm, seen = build(), []
        for k in range(int(d["end"][i])):
            seen.append((alarm.score(obs[i, k].astype(np.float32)), alarm.healthy))
        live, healthy = np.array(seen).T
        off, switched = max(off, np.abs(live - batch[i, :len(live)])[C.START:].max()), switched + np.abs(np.diff(healthy)).sum()
    print(f"{split}, robot version against this one: largest difference {off:.1e} over {walks} walks with {switched:.0f} switches")
    assert off < 1e-2


def gates(nets, freeze=False):
    """Where to switch between the two alarms, and which conditions to calibrate on."""
    names = "usual", "x1.5", "x2", "noisy", "onset", "brief", "high"
    D = {f"{k}_{c}": prepare(f"{k}_{c}", nets) for k in ("calib", "dev") for c in names}
    shift = fit_shift(prepare("val", nets), "mean", np.zeros(4))
    normal = np.nanmedian(D["calib_usual"]["z"][:, 60:300], (0, 1))
    low = {k: adjusted(d, "mean", shift) for k, d in D.items()}
    pick = lambda S, c: C.conformal_threshold(T.safe_peaks(S[f"calib_{c}"], D[f"calib_{c}"]), 0.05)
    tn, tu = pick(low, "noisy"), pick({k: d["any-time"] for k, d in D.items()}, "usual")
    for ratio in (RATIO,) if freeze else (1.2, 1.35, 1.5, 1.75, 2.5):
        gate = normal + np.log(ratio)
        S = {k: np.where((d["z"] < gate).all(-1), d["any-time"] - tu, low[k] - tn) for k, d in D.items()}
        tau = {c: pick(S, c) for c in names}
        print(f"switch at {ratio}: thresholds", {c: round(t, 2) for c, t in tau.items()})
        if freeze:
            t = max(tau[c] for c in names[:4])
            dev = {c: T.report(S[f"dev_{c}"], D[f"dev_{c}"], t)["all"] for c in names}
            (ROOT / "results/switch.json").write_text(json.dumps(
                {"ratio": ratio, "gate": gate.tolist(), "quick_offset": tu, "steady_offset": tn, "threshold": t, "calibrated": names[:4],
                 "thresholds": tau, "anchors": shift.anchors.tolist(), "shifts": shift.shifts.tolist(), "dev": dev}, indent=1))
            torch.save({k: n.state_dict() for k, n in nets.items()}, ROOT / "results/forecaster_switch.pt")
            for split in ("dev_usual", "dev_x1.5", "dev_onset"):
                check(S[split], D[split], split)
        for cs in (names[:4], names[:5]):
            t = max(tau[c] for c in cs)
            r = {c: T.report(S[f"dev_{c}"], D[f"dev_{c}"], t)["all"] for c in names}
            print(f"   to {cs[-1]:6s} {t:5.2f} " + "  ".join(
                f"{c} {x['false_alarm']:5.1%} {x['warned_300ms']:4.0%} {x['median_delay_s']:.2f}s" for c, x in r.items()), flush=True)


def main():
    T.SET, T.WORK = "robust", T.CACHE / "trainer_robust"
    torch.set_num_threads(4)
    KEEP.mkdir(exist_ok=True)
    nets = networks()
    if "--gates" in sys.argv:
        return gates(nets)
    if "--freeze" in sys.argv:
        return gates(nets, True)
    D = {f"{k}_{c}": prepare(f"{k}_{c}", nets) for k in ("calib", "dev") for c in E10.CONDITIONS}
    val = prepare("val", nets)
    med = {c: np.nanmedian(D[f"calib_{c}"]["z"][:, 60:300], (0, 1)) for c in E10.CONDITIONS}
    print("noise level", {c: m.round(2).tolist() for c, m in med.items()})
    limit = np.nanmax(D["calib_noisy"]["z"][:, 60:300], (0, 1))
    gate = (med["usual"] + med["noisy"]) / 2 - np.log(4) / 4          # healthy: every channel below about 1.4 times normal
    designs = {}
    for name in ("s", "mean", "any-time"):
        designs[f"{name}, constant"] = lambda d, n=name: d[n]
        shift = fit_shift(val, name, limit)
        designs[f"{name}, follows noise"] = lambda d, n=name, f=shift: adjusted(d, n, f)

    def table(label, f):
        S = {k: f(d) for k, d in D.items()}
        tau = {c: C.conformal_threshold(T.safe_peaks(S[f"calib_{c}"], D[f"calib_{c}"]), 0.05) for c in E10.CONDITIONS}
        for g, cs in GUARANTEES.items():
            t = max(tau[c] for c in cs)
            r = {c: T.report(S[f"dev_{c}"], D[f"dev_{c}"], t)["all"] for c in E10.CONDITIONS}
            print(f"{label:26s} {g:12s} {t:6.2f} " + "  ".join(
                f"{c} {x['false_alarm']:5.1%} {x['warned_300ms']:4.0%} {x['median_delay_s']:.2f}s" for c, x in r.items()), flush=True)

    print("per condition: false alarms, falls warned 0.3 s ahead, median delay")
    for label, f in designs.items():
        table(label, f)
    # Two alarms: the any-time one while the sensors measure healthy, the noise-following one otherwise.
    follow = designs["mean, follows noise"]
    n, u = D["calib_noisy"], D["calib_usual"]
    tn = C.conformal_threshold(T.safe_peaks(follow(n), n), 0.05)
    tu = C.conformal_threshold(T.safe_peaks(u["any-time"], u), 0.05)
    def switch(d):
        healthy = (d["z"] < gate).all(-1)
        return np.where(healthy, d["any-time"] - tu, follow(d) - tn)
    print("healthy share of steps", {c: round(float((D[f"dev_{c}"]["z"][:, 60:300] < gate).all(-1).mean()), 3) for c in E10.CONDITIONS})
    table("switch", switch)


if __name__ == "__main__":
    main()
