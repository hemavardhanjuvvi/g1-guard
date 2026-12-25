"""Train and calibrate a forecaster that is as quick late in a walk, and after earlier pushes, as at the usual push time.

    python scripts/11a_train_anytime.py          # needs results/cache/anytime_*.npz from 10_anytime_data.py

Writes results/forecaster_anytime.pt and results/anytime.json. Trained variants are kept in results/cache/trainer/
and are not trained again. train = fit, val = early stopping and choice of variant, calib = threshold only, dev = report.
"""
import argparse
import importlib
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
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
ALPHA, BINS = 0.05, (1.5, 3.5, 6.0, 9.0, 13.2)
ALPHAS = np.arange(0.02, 0.101, 0.01)    # variants are compared over a range of false-alarm rates, not at one noisy threshold

# labels "window": falls within 2 s, as in 1_forecast.py. "push": positive only from the push that caused the fall.
# focus: extra loss weight in the first 0.5 s after each push. crop: share of walks whose memory starts at a random moment.
VARIANTS = {
    "fine-tune, window labels": dict(labels="window", init="old", lr=1e-3),
    "scratch, window labels": dict(labels="window"),
    "scratch, push labels": dict(labels="push"),
    "push labels + focus": dict(labels="push", focus=4.0),
    "push labels + focus + crop": dict(labels="push", focus=4.0, crop=0.5),
}


# --- Data ---

def stored_array(path, name):
    """Map one array of an uncompressed .npz without reading it into memory."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + ".npy")
    assert info.compress_type == zipfile.ZIP_STORED
    with open(path, "rb") as f:
        f.seek(info.header_offset + 26)
        a, b = np.frombuffer(f.read(4), "<u2")
        f.seek(info.header_offset + 30 + int(a) + int(b))
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        return np.memmap(path, dtype, "r", f.tell(), shape, "F" if fortran else "C")


def load(split):
    """The saved walks, plus the end of each one and the first step at which each of its pushes can be seen."""
    path = CACHE / f"anytime_{split}.npz"
    with np.load(path) as z:
        d = {k: z[k] for k in ("valid", "fall", "steps", "last_push")} | {"seed0": int(z["seed0"])}
    d["obs"] = stored_array(path, "obs")
    d["end"] = np.where(d["fall"] >= 0, d["fall"], d["steps"])
    kind, d["pushes"] = E10.SPLITS[split][2], []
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

def fit(d, val, labels="window", init=None, lr=4e-3, focus=1.0, crop=0.0, epochs=14, seed=0, batch=64, log=print):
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
            s = np.where(r.random(batch) < crop, r.integers(0, np.maximum(1, d["end"][idx] - 100)), 0)
            L = int((d["end"][idx] - s).max())
            at = np.minimum(s[:, None] + np.arange(L), y.shape[1] - 1)
            x = torch.from_numpy(np.stack([d["obs"][i][a] for i, a in zip(idx, at)]).astype(np.float32))
            m = np.take_along_axis(w[idx], at, 1) * ((s == 0)[:, None] | (np.arange(L) >= C.START))
            m, target = torch.from_numpy(m.astype(np.float32)), torch.from_numpy(np.take_along_axis(y[idx], at, 1))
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
    return {"delay": float(m[0]), "warned": float(m[1]), "median_delay": float(m[2])}


def report(s, d, tau, after_push_only=False):
    """False alarms on safe walks, and warnings on falls, overall and by time of the last push."""
    alarm, safe = C.first_alarm(s, tau) >= 0, d["unaided"] & (d["fall"] < 0)
    if after_push_only:       # also judge walks that were helped earlier, from the last push on
        alarm = C.first_alarm(after_last_push(s, d)[0], tau) >= 0
        safe = (d["fall"] < 0) & (d["last"] >= 0) & (d["start"] <= d["last"])
    t, warned, _, ok = delays(s, d, tau, after_push_only)
    when = d["last_push"]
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


def job(args):
    """Train one variant on one core. A small recurrent network gains little from more cores, so variants run side by side."""
    name, seed, epochs = args
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    t0, val = time.time(), load("val")
    net = fit(load("train"), val, seed=seed, epochs=epochs, log=lambda x, **k: print(f"{name}, seed {seed}:{x}", **k), **VARIANTS[name])
    m = val_metrics(scores(net, val), val) | {"train_s": time.time() - t0}
    saved(name, seed).with_suffix(".json").write_text(json.dumps(m))
    torch.save(net.state_dict(), saved(name, seed))


def train_missing(runs, a):
    todo = [(name, seed, a.epochs) for name, seed in runs if not saved(name, seed).exists()]
    if todo:
        with Pool(min(a.workers, len(todo))) as pool:
            pool.map(job, todo, chunksize=1)
    return {(name, seed): json.loads(saved(name, seed).with_suffix(".json").read_text()) for name, seed in runs}


def network(path):
    net = F.GRUForecaster()
    net.load_state_dict(torch.load(path))
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4, help="variants trained at the same time, one core each")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seeds", type=int, default=3, help="seeds for the best two variants")
    a = ap.parse_args()
    torch.set_num_threads(4)
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"      # for the workers
    val, old = load("val"), network(ROOT / "results" / "forecaster.pt")
    tau_old = json.loads((ROOT / "results" / "forecast.json").read_text())["methods"]["Learned (GRU)"]["0.05"]["threshold"]

    runs = train_missing([(name, 0) for name in VARIANTS], a)
    best = sorted(VARIANTS, key=lambda k: runs[k, 0]["delay"])[:2]
    runs |= train_missing([(name, seed) for name in best for seed in range(1, a.seeds)], a)
    table = {"old forecaster": [val_metrics(scores(old, val), val)]} | {k: [m for (n, _), m in runs.items() if n == k] for k in VARIANTS}
    print("val, averaged over false-alarm rates of 2 to 10%")
    for k, ms in table.items():
        print(f"   {k:28s}", "  |  ".join(f"delay {m['delay']:.3f}  warned {m['warned']:.3f}  median {m['median_delay']:.3f}" for m in ms))
    name = min(best, key=lambda k: np.mean([m["delay"] for m in table[k]]))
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
