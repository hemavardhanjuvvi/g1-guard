"""Let the alarm's threshold follow the measured sensor noise: compare designs on the development walks.

    python scripts/14_noise_threshold.py        # needs results/cache/robust_*.npz and the networks of 11a_train_anytime.py

val = how the threshold follows the noise, calib = the constant that gives the 5%, dev = report. No new walks are simulated.
    ... --gates     # two alarms and a switch: where to switch. Needs results/cache/mild_*.npz too (10_anytime_data.py --set mild)
    ... --freeze    # the chosen one -> results/switch.json, results/forecaster_switch.pt
    ... --sudden    # a quick check for noise that starts during the walk: designs. Needs sudden_*.npz too (--set sudden)
    ... --freeze-sudden    # the chosen one -> results/switch_sudden.json (same networks)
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


def which(split):
    c = split.split("_")[-1]
    return "mild" if c in E10.LEVELS else "sudden" if c in E10.ONSETS else "robust"


def networks():
    R = ROOT / "results"
    out = {f"s{k}": T.network(T.saved("scratch, push labels, focus", k)) for k in range(3)}
    return out | {"any-time": T.network(R / "forecaster_anytime.pt")}


def prepare(split, nets):
    """Walks with the noise level at every step and the score of every network, cached."""
    T.SET = which(split)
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


def check(batch, d, split, walks=5, settings="switch.json"):
    """The version that runs on the robot must agree with this one at every step."""
    T.SET = which(split)
    build, off, switched, obs = H.load_switch(ROOT / "results", settings), 0.0, 0, T.load(split)["obs"]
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


def residuals(split):
    """How much the sensors contradict each other at every step, without any averaging. [N,T,4], cached."""
    path = KEEP / f"{split}_residuals.npy"
    if not path.exists():
        T.SET = which(split)
        obs = T.load(split)["obs"]
        out = np.zeros(obs.shape[:2] + (4,), np.float32)
        for i in range(0, len(obs), 50):
            o = obs[i:i + 50].astype(np.float32)
            out[i:i + 50, 2:] = H._residuals(o[:, :-2], o[:, 1:-1], o[:, 2:])
        np.save(path, out)
    return np.load(path)


def recent(r, w):
    """Median of the last w steps."""
    out = r.copy()
    if w > 1:
        out[:, w - 1:] = np.median(np.lib.stride_tricks.sliding_window_view(r, w, axis=1), -1)
    return out


def sudden(nets):
    """A second, quick check of the noise, so that the any-time forecaster is dropped as soon as noise starts."""
    names = "usual", "x1.5", "x2", "noisy", "onset", "brief", "high"
    D = {f"{k}_{c}": prepare(f"{k}_{c}", nets) for k in ("calib", "dev") for c in names}
    D |= {f"dev_{c}": prepare(f"dev_{c}", nets) for c in E10.ONSETS}
    R = {k: residuals(k) for k in D}
    c = json.loads((ROOT / "results/switch.json").read_text())
    shift = H.ThresholdShift(c["anchors"], c["shifts"], c["gate"])
    low = {k: adjusted(d, "mean", shift) - c["steady_offset"] for k, d in D.items()}
    slow = {k: (d["z"] < np.array(c["gate"])).all(-1) for k, d in D.items()}
    d, s = D["dev_onset"], np.where(slow["dev_onset"], D["dev_onset"]["any-time"] - c["quick_offset"], low["dev_onset"])
    T.SET = "mild"
    first, start = C.first_alarm(s, c["threshold"]), np.array([E10.scenario(d["seed0"] + i, "single:onset")[0].fault_time / 0.02 for i in range(len(s))])
    lag = (first - start)[(d["fall"] < 0) & (first >= 0)]
    print("false alarms, steps after the noise starts, deciles", np.percentile(lag, range(0, 101, 10)).round().tolist())
    grav, angle, every = [0], [2], [0, 1, 2, 3]
    for label, ch, w, ratio in [("as it is", None, 1, 1)] + [(f"{n} w{w} x{q}", ch, w, q) for n, ch in (("angle", angle), ("angle+gravity", grav + angle), ("all", every))
                                                           for w in (1, 3) for q in (1.7, 2.3)]:
        quick = {}
        for k in D:
            quick[k] = np.ones(slow[k].shape, bool)
            if ch:
                normal = np.median(recent(R["calib_usual"][:200, 60:300][..., ch], w), (0, 1))
                quick[k] = (recent(R[k][..., ch], w) < ratio * normal).all(-1)
        S_ = {k: np.where(slow[k] & quick[k], D[k]["any-time"] - c["quick_offset"], low[k]) for k in D}
        tau = {n: C.conformal_threshold(T.safe_peaks(S_[f"calib_{n}"], D[f"calib_{n}"]), 0.05) for n in names}
        print(f"{label}: quick check passes on healthy steps {quick['dev_usual'][:, 60:300].mean():.1%}; thresholds", {n: round(t, 2) for n, t in tau.items()})
        for t in (max(tau[n] for n in names[:4]), max(tau[n] for n in names[:5])):
            r = {n: T.report(S_[f"dev_{n}"], D[f"dev_{n}"], t)["all"] for n in (*names, *E10.ONSETS)}
            print(f"   {t:5.2f} " + "  ".join(f"{n} {x['false_alarm']:5.1%} {x['warned_300ms']:4.0%} {x['median_delay_s']:.2f}s" for n, x in r.items()), flush=True)


def freeze_sudden(nets):
    """Chosen: gravity and joint angle, one step, 2.3 times normal. These two compare a sensor with another one, so a push hardly
    moves them; gyro and joint speed are only compared with their own past."""
    names = "usual", "x1.5", "x2", "noisy", "onset"
    c = json.loads((ROOT / "results/switch.json").read_text())
    shift = H.ThresholdShift(c["anchors"], c["shifts"], c["gate"])
    normal = np.median(residuals("calib_usual")[:200, 60:300], (0, 1))
    limit = np.where([True, False, True, False], 2.3 * normal, np.inf)
    D, S = {}, {}
    for k in [f"{a}_{n}" for a in ("calib", "dev") for n in names] + [f"dev_{n}" for n in E10.ONSETS]:
        d = D[k] = prepare(k, nets)
        ok = (d["z"] < np.array(c["gate"])).all(-1) & (residuals(k) < limit).all(-1)
        S[k] = np.where(ok, d["any-time"] - c["quick_offset"], adjusted(d, "mean", shift) - c["steady_offset"])
    tau = {n: C.conformal_threshold(T.safe_peaks(S[f"calib_{n}"], D[f"calib_{n}"]), 0.05) for n in names}
    c |= {"sudden": [float(x) if np.isfinite(x) else None for x in limit], "threshold": max(tau.values()), "calibrated": names, "thresholds": tau,
          "dev": {k[4:]: T.report(S[k], D[k], max(tau.values()))["all"] for k in D if k.startswith("dev")}}
    (ROOT / "results/switch_sudden.json").write_text(json.dumps(c, indent=1))
    print("threshold", c["threshold"], tau)
    for split in ("dev_usual", "dev_onset"):
        check(S[split], D[split], split, settings="switch_sudden.json")


def main():
    T.SET, T.WORK = "robust", T.CACHE / "trainer_robust"
    torch.set_num_threads(4)
    KEEP.mkdir(exist_ok=True)
    nets = networks()
    if "--gates" in sys.argv:
        return gates(nets)
    if "--freeze-sudden" in sys.argv:
        return freeze_sudden(nets)
    if "--sudden" in sys.argv:
        return sudden(nets)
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
