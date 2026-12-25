"""Train and calibrate a forecaster that is as quick late in a walk, and after earlier pushes, as at the usual push time.

    python scripts/11a_train_anytime.py          # needs results/cache/anytime_*.npz from 10_anytime_data.py

Writes results/forecaster_anytime.pt and results/anytime.json. Trained variants are kept in results/cache/trainer/ and
are only trained again if the data is newer or the settings changed. One process, about 1 GB: the walks are mapped from disk, never loaded whole.
train = fit, val = early stopping and choice of variant, calib = threshold only, dev = report.
"""
import argparse
import importlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from g1guard import calibration as C
from g1guard import forecaster as F

E10 = importlib.import_module("10_anytime_data")
CACHE, WORK = ROOT / "results" / "cache", ROOT / "results" / "cache" / "trainer"
SET = "anytime"                          # or "robust": see main_robust
ALPHA, BINS = 0.05, (1.5, 3.5, 6.0, 9.0, 13.2)
ALPHAS = np.arange(0.02, 0.101, 0.01)    # variants are compared over a range of false-alarm rates, not at one noisy threshold

# labels "push": positive only from the push that caused the fall; before it, 0, or no label in the last 2 s if there were earlier pushes.
# labels "window": falls within 2 s, as in 1_forecast.py. About two thirds of those steps lie before the push, which rewards guessing when
# a push is due. val has the same push times and cannot penalise that, so these are trained for comparison and never chosen.
# focus: loss weight in the first 0.5 s after each push.
VARIANTS = {
    "fine-tune, push labels, focus": dict(labels="push", focus=4.0, init="old", lr=1e-3),
    "scratch, push labels, focus": dict(labels="push", focus=4.0),
    "fine-tune, window labels": dict(labels="window", init="old", lr=1e-3),
    "scratch, window labels": dict(labels="window"),
}


# --- Data ---

def mapped_obs(path):
    """The observations as a memory map, from a copy extracted once: arrays inside an .npz cannot be mapped."""
    out = WORK / path.stem
    if not (out / "obs.npy").exists() or (out / "obs.npy").stat().st_mtime < path.stat().st_mtime:
        with zipfile.ZipFile(path) as z:
            z.extract("obs.npy", out)
    return np.load(out / "obs.npy", mmap_mode="r")


def load(split):
    """The saved walks, plus the end of each one and the first step at which each of its pushes can be seen."""
    path = CACHE / f"{SET}_{split}.npz"
    with np.load(path) as z:
        d = {k: z[k] for k in ("valid", "fall", "steps", "last_push")} | {"seed0": int(z["seed0"])}
    d["obs"] = mapped_obs(path)
    d["end"] = np.where(d["fall"] >= 0, d["fall"], d["steps"])
    kind, d["pushes"] = E10.SETS[SET][split][2], []
    for i, end in enumerate(d["end"]):
        sc, steps, _ = E10.scenario(d["seed0"] + i, kind)      # draws the scenario again; simulates nothing
        times = [sc.push_time, *(p[0] for p in sc.more_pushes)] if sc.push_impulse else []
        assert steps == d["steps"][i] and np.isclose(max(times, default=-1.0), d["last_push"][i])
        d["pushes"].append([k for k in (int(t / 0.02) + 1 for t in times) if k < end])
    d["last"] = np.array([p[-1] if p else -1 for p in d["pushes"]])          # last push that landed before the end
    d["start"] = np.where(d["valid"].any(1), d["valid"].argmax(1), d["end"])  # first step with a known label
    d["unaided"] = d["valid"][:, 0]
    return d


def targets(d, labels="window", focus=1.0):
    """(y, weight) per step. Weight 0: warm-up, helped, after the end, or label unknown."""
    T = d["valid"].shape[1]
    y, _ = F.targets_and_mask(d["fall"], T)
    t = np.arange(T)[None]
    w = (d["valid"] & (t >= C.START) & (t < d["end"][:, None])).astype(np.float32)
    for i, (p, fall) in enumerate(zip(d["pushes"], d["fall"])):
        if labels == "push" and fall >= 0 and p:
            y[i] = 0
            y[i, p[-1]:fall] = 1
            if len(p) > 1:       # was it already falling from the pushes before? Unknown, so no label
                w[i, max(p[0], p[-1] - F.HORIZON):p[-1]] = 0
        near = np.zeros(T, bool)
        for k in p:
            near[k:k + 25] = True
        w[i, near] *= focus
    return y, w


# --- Training ---

def fit(d, val, labels="window", init=None, lr=4e-3, focus=1.0, epochs=14, seed=0, batch=64, log=print):
    torch.manual_seed(seed)
    r, net = np.random.default_rng([seed, 11]), F.GRUForecaster()
    y, w = targets(d, labels, focus)
    yv, wv = targets(val, labels, focus)
    if init == "old":
        net = network(ROOT / "results" / "forecaster.pt")
    else:                                                       # same input scaling as F.train: labelled steps only
        i = np.sort(r.choice(len(y), min(1500, len(y)), replace=False))
        keep = torch.from_numpy(np.concatenate([d["obs"][j][w[j] > 0] for j in i]).astype(np.float32))
        net.mean.copy_(keep.mean(0)); net.std.copy_(keep.std(0) + 1e-3)
    n = len(y) // batch
    opt = torch.optim.AdamW(net.parameters(), lr / 2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs * n)
    bce, best, state, t0 = nn.BCEWithLogitsLoss(reduction="none"), np.inf, None, time.time()
    for e in range(epochs):
        net.train()
        order = np.argsort(d["end"] + r.uniform(0, 80, len(y)))              # similar lengths together: less padding
        order = order[np.sort(r.permutation(len(y))[:n * batch])]            # leave out a random remainder
        for b in r.permutation(n):
            idx = np.sort(order[b * batch:(b + 1) * batch])
            L = int(d["end"][idx].max())
            x = torch.from_numpy(np.stack([d["obs"][i][:L] for i in idx]).astype(np.float32))
            target, m = torch.from_numpy(y[idx, :L]), torch.from_numpy(w[idx, :L])
            loss = (bce(net(x)[0], target) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        net.eval()
        sv = scores(net, val)
        seen = wv > 0
        vl = float((np.logaddexp(0, np.where(yv > 0, -sv, sv)[seen]) * wv[seen]).sum() / wv.sum())
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        m = val_metrics(sv, val)
        log(f"  epoch {e:2d}  val loss {vl:.4f}  delay {m['delay']:.3f} s  warned {m['warned']:.3f}  {time.time() - t0:.0f}s", flush=True)
    net.load_state_dict(state)
    return net.eval()


# --- Scoring and evaluation. Scores are -inf after the end of a walk, so padding can never raise or calibrate an alarm ---

def scores(net, d):
    out = np.full(d["valid"].shape, -np.inf, np.float32)
    with torch.no_grad():
        for c in np.array_split(np.argsort(d["end"]), max(1, len(out) // 100)):
            L = int(d["end"][c].max())
            out[c, :L] = net(torch.from_numpy(np.stack([d["obs"][i][:L] for i in c]).astype(np.float32)))[0].numpy()
    out[np.arange(out.shape[1])[None] >= d["end"][:, None]] = -np.inf
    return out


def safe_peaks(s, d):
    """Highest score of every unaided walk that did not fall, over its real steps."""
    ok = d["unaided"] & (d["fall"] < 0)
    return C.peak_scores(s[ok], d["fall"][ok])


def after_last_push(s, d):
    """(scores from the last push on, falls to judge): the push must land while the robot is unaided."""
    p = np.maximum(d["last"], C.START)
    ok = (d["fall"] >= 0) & (d["last"] >= 0) & (d["start"] <= p) & (p < d["fall"])
    return np.where(np.arange(s.shape[1])[None] >= p[:, None], s, -np.inf), ok


def delays(s, d, tau, after_push_only):
    """Per judged fall: seconds from push to alarm (inf: none before the fall) and whether it came at least 0.3 s ahead.
    Otherwise the first alarm of the whole walk counts, and one raised before the push is a miss."""
    cut, ok = after_last_push(s, d)
    a, p, f = C.first_alarm(cut if after_push_only else s, tau)[ok], d["last"][ok], d["fall"][ok]
    hit = (a >= p) & (a < f)
    return np.where(hit, (a - p) * 0.02, np.inf), hit & ((f - a) * 0.02 >= 0.3 - 1e-9), (f - p) * 0.02, ok


def val_metrics(s, d):
    """Averages over ALPHAS. delay: push to alarm, where a missed fall counts its whole duration."""
    peaks, rows = safe_peaks(s, d), []
    for a in ALPHAS:
        t, warned, whole, _ = delays(s, d, C.conformal_threshold(peaks, a), True)
        rows.append((np.minimum(t, whole).mean(), warned.mean(), np.median(t)))
    m = np.mean(rows, 0)
    return {"delay": float(m[0]), "warned": float(m[1]), "median_delay": float(m[2]), "threshold_val": C.conformal_threshold(peaks, ALPHA)}


def report(s, d, tau, after_push_only=False):
    """False alarms on safe walks, and warnings on falls, overall and by time of the last push."""
    alarm, safe = C.first_alarm(s, tau) >= 0, d["unaided"] & (d["fall"] < 0)
    if after_push_only:       # also judge walks that were helped earlier, from the last push on
        alarm = C.first_alarm(after_last_push(s, d)[0], tau) >= 0
        safe = (d["fall"] < 0) & (d["last"] >= 0) & (d["start"] <= d["last"])
    t, warned, _, ok = delays(s, d, tau, after_push_only)
    when = np.where(d["last"] < 0, -1, (d["last"] - 1) * 0.02)     # last push that landed
    out = {}
    for name, lo, hi in [("all", -9, 99)] + [(f"{a}-{b}", a, b) for a, b in zip(BINS, BINS[1:])]:
        at = (when >= lo) & (when <= hi if hi == BINS[-1] else when < hi)
        g, h = safe & at, at[ok]
        k, n, nf = int(alarm[g].sum()), int(g.sum()), int(h.sum())
        out[name] = {"false_alarm": k / max(n, 1), "false_alarm_ci": C.binomial_ci(k, n) if n else None, "n_safe": n, "n_falls": nf,
                     "median_delay_s": float(np.median(t[h])) if nf else None, "warned_300ms": float(warned[h].mean()) if nf else None,
                     "warned_ci": C.binomial_ci(int(warned[h].sum()), nf) if nf else None}
    return out


def show(title, rep):
    print(title)
    for name, r in rep.items():
        if r["n_falls"]:
            lo, hi = r["false_alarm_ci"] or (0, 1)
            print(f"   push {name:9s} FA {r['false_alarm']:.3f} [{lo:.3f}, {hi:.3f}] of {r['n_safe']:4d}   "
                  f"delay {r['median_delay_s']:.2f} s   warned {r['warned_300ms']:.3f} of {r['n_falls']}")


# --- Main ---

def saved(name, seed):
    return WORK / (name.replace(", ", "_").replace(" + ", "_").replace(" ", "-") + f"_s{seed}.pt")


def train_missing(runs, epochs):
    """Train what is missing, older than the data or made with other settings, one network at a time. Returns val metrics."""
    out, made = {}, max((CACHE / f"{SET}_{k}.npz").stat().st_mtime for k in ("train", "val"))
    for name, seed in runs:
        path = saved(name, seed)
        settings, log = VARIANTS[name] | {"epochs": epochs}, path.with_suffix(".json")
        known = json.loads(log.read_text()).get("settings") if log.exists() else None
        if not path.exists() or path.stat().st_mtime < made or known != settings:
            print(f"{name}, seed {seed}", flush=True)
            t0, val = time.time(), load("val")
            net = fit(load("train"), val, seed=seed, epochs=epochs, **VARIANTS[name])
            m = val_metrics(scores(net, val), val) | {"train_s": time.time() - t0, "settings": settings}
            log.write_text(json.dumps(m))
            torch.save(net.state_dict(), path)
        out[name, seed] = json.loads(log.read_text())
    return out


def network(path):
    net = F.GRUForecaster()
    net.load_state_dict(torch.load(path))
    return net.eval()


def main_robust(seeds, epochs):
    """The chosen recipe on the varied walks. The threshold is the largest of four, so each calibrated condition gets its 5%."""
    name, val, out = "scratch, push labels, focus", load("val"), {}
    runs = train_missing([(name, seed) for seed in range(seeds)], epochs)
    seed = min(range(seeds), key=lambda k: runs[name, k]["delay"])
    net = network(saved(name, seed))
    taus = {}
    for c in E10.CONDITIONS:
        d = load(f"calib_{c}")
        taus[c] = C.conformal_threshold(safe_peaks(scores(net, d), d), ALPHA)
    tau = max(taus.values())
    print("val", {k[1]: m["delay"] for k, m in runs.items()}, "seed", seed, "thresholds", taus)
    R = ROOT / "results"
    old = json.loads((R / "forecast.json").read_text())["methods"]["Learned (GRU)"]["0.05"]["threshold"]
    rivals = {"original": (network(R / "forecaster.pt"), old), "any-time": (network(R / "forecaster_anytime.pt"),
              json.loads((R / "anytime.json").read_text())["threshold"]), "robust": (net, tau)}
    for c in E10.CONDITIONS:
        d = load(f"dev_{c}")
        out[c] = {k: report(scores(n, d), d, t)["all"] for k, (n, t) in rivals.items()}
        out[c]["robust, own threshold"] = report(scores(net, d), d, taus[c])["all"]
        for k, r in out[c].items():
            print(f"dev {c:6s} {k:22s} false alarms {r['false_alarm']:.1%} of {r['n_safe']}   warned {r['warned_300ms']:.0%} of {r['n_falls']}   delay {r['median_delay_s']:.2f} s")
    torch.save(net.state_dict(), R / "forecaster_robust.pt")
    (R / "robust.json").write_text(json.dumps({"threshold": tau, "alpha": ALPHA, "thresholds": taus, "seed": seed, "dev": out}, indent=1))


def main():
    global SET, WORK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=2, help="more did not train faster")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=3, help="seeds for the best variant")
    ap.add_argument("--set", choices=E10.SETS, default="anytime")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    if a.set == "robust":
        SET, WORK = "robust", CACHE / "trainer_robust"
    WORK.mkdir(parents=True, exist_ok=True)
    if a.set == "robust":
        return main_robust(a.seeds, a.epochs)
    val, old = load("val"), network(ROOT / "results" / "forecaster.pt")
    tau_old = json.loads((ROOT / "results" / "forecast.json").read_text())["methods"]["Learned (GRU)"]["0.05"]["threshold"]

    runs = train_missing([(name, 0) for name in VARIANTS], a.epochs)
    name = min((k for k in VARIANTS if "push" in k), key=lambda k: runs[k, 0]["delay"])
    runs |= train_missing([(name, seed) for seed in range(1, a.seeds)], a.epochs)
    table = {"old forecaster": [val_metrics(scores(old, val), val)]} | {k: [m for (n, _), m in runs.items() if n == k] for k in VARIANTS}
    print("val, averaged over false-alarm rates of 2 to 10%")
    for k, ms in table.items():
        print(f"   {k:28s}", "  |  ".join(f"delay {m['delay']:.3f}  warned {m['warned']:.3f}  median {m['median_delay']:.3f}" for m in ms))
    seed = int(np.argmin([m["delay"] for m in table[name]]))
    net = network(saved(name, seed))
    print(f"chosen on val: {name}, seed {seed}")

    cal = load("calib")
    peaks, peaks_old = (safe_peaks(scores(n, cal), cal) for n in (net, old))
    tau, tau_re = C.conformal_threshold(peaks, ALPHA), C.conformal_threshold(peaks_old, ALPHA)
    print(f"threshold {tau:.3f} from {len(peaks)} safe walks; old alarm: stored {tau_old:.3f}, recalibrated {tau_re:.3f}")
    res = {}
    for split in ("dev", "dev_mixed"):
        dv = load(split)
        so, sn = scores(old, dv), scores(net, dv)
        res[split] = {k: report(s, dv, t, split == "dev_mixed") for k, s, t in
                      (("old", so, tau_old), ("old recalibrated", so, tau_re), ("new", sn, tau))}
        for k, rep in res[split].items():
            show(f"{split}: {k}", rep)
    torch.save(net.state_dict(), ROOT / "results" / "forecaster_anytime.pt")
    (ROOT / "results" / "anytime.json").write_text(json.dumps(
        {"threshold": tau, "alpha": ALPHA, "n_calib_safe": len(peaks), "n_calib": len(cal["fall"]), "variant": name, "seed": seed,
         "threshold_old": tau_old, "threshold_old_recalibrated": tau_re, "val": table, **res}, indent=1))


if __name__ == "__main__":
    main()
