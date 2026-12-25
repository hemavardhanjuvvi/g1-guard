"""Draw the results figure and print the statistics quoted in DESIGN.md."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from g1guard.calibration import binomial_ci, first_alarm

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = {"Learned (GRU)": ("gru", "#257de0"), "Capture point": ("capture", "#f47230"), "Tilt": ("tilt", "#00b894")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})


REAL = ("Learned + rescue, delay predicted", "Fast network")   # arms that could run today


def load():
    fc = json.loads((ROOT / "results/forecast.json").read_text())
    rs = json.loads((ROOT / "results/rescue.json").read_text())
    extra = ROOT / "results/rescue_fast.json"      # same trials, rescued by the fast network
    if extra.exists():
        for k, v in json.loads(extra.read_text())["arms"].items():
            rs["arms"].setdefault(k, v)
    return fc, rs


def arm_stats(rs):
    seeds = [str(s) for s in rs["seeds"]]
    A = rs["arms"]
    fell = {a: np.array([A[a][s]["fall"] >= 0 for s in seeds]) for a in A}
    base = fell["Walking policy alone"]
    ref = fell["Learned alarm + rescue"]
    out = {}
    for a, f in fell.items():
        k, n = int((base & ~f).sum()), int(base.sum())
        hs = np.array([A[a][s]["head_speed"] for s in seeds], float)
        better, worse = int((f & ~ref).sum()), int((~f & ref).sum())
        out[a] = dict(prevented=k, n=n, ci=binomial_ci(k, n), caused=int((~base & f).sum()), n_safe=int((~base).sum()),
                      fall_rate=float(f.mean()), head_all_falls=float(np.nanmedian(hs[f])),
                      p_vs_learned=float(binomtest(better, better + worse).pvalue) if better + worse else 1.0)
    both = fell["Learned alarm + rescue"] & fell["Learned + rescue + crouch"]
    h = {a: np.array([A[a][s]["head_speed"] for s in seeds], float)[both] for a in ("Learned alarm + rescue", "Learned + rescue + crouch")}
    d = h["Learned + rescue + crouch"] - h["Learned alarm + rescue"]
    d = d[np.isfinite(d)]
    bs = np.median(np.random.default_rng(0).choice(d, (5000, len(d))), 1)
    out["_crouch_paired"] = dict(n=len(d), median_change=float(np.median(d)), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])])
    return out


def main():
    fc, rs = load()
    st = arm_stats(rs)
    (ROOT / "results/summary.json").write_text(json.dumps(st, indent=1))
    for a, r in st.items():
        print(a, r)

    fig = plt.figure(figsize=(16, 4.8))
    ax = [fig.add_axes([x, 0.14, w, 0.76]) for x, w in ((0.04, 0.24), (0.43, 0.2), (0.69, 0.3))]
    # 1. Warning time
    z = np.load(ROOT / "results/test_scores.npz")
    fall, x = z["fall"], np.arange(0, 1.001, 0.02)
    for name, (key, c) in SERIES.items():
        al = first_alarm(z[key].astype(float), fc["methods"][name]["0.05"]["threshold"])[fall >= 0]
        lead = np.where((al >= 0), (fall[fall >= 0] - al) * 0.02, -1)
        y = [100 * (lead >= t - 1e-9).mean() for t in x]
        y[0] = 100 * (lead > 0).mean()
        ax[0].plot(x, y, color=c, lw=2, label=name.replace("Learned (GRU)", "Learned forecaster"), solid_capstyle="round")
    ax[0].set(title="Falls warned in time, by warning needed", xlabel="Warning before the fall (s)", ylabel="Share of falls (%)", xlim=(0, 1), ylim=(0, 102))
    ax[0].legend(frameon=False, loc="upper right"); ax[0].grid(axis="y", color=GRID, lw=1)

    # 2. Prevented falls
    order = ["Tilt alarm + rescue", "Capture alarm + rescue", "Learned + rescue, delay predicted", "Fast network",
             "Learned alarm + rescue", "Push known instantly + rescue", "Teacher, instant"]
    order = [a for a in order if a in st][::-1]
    for i, a in enumerate(order):
        r = st[a]; v = 100 * r["prevented"] / r["n"]; lo, hi = (100 * q for q in r["ci"])
        ax[1].barh(i, v, height=0.55, color="#257de0" if a in REAL else "#b9bec6")
        ax[1].plot([lo, hi], [i, i], color=INK, lw=1)
        ax[1].text(hi + 1, i, f"{v:.0f}%", va="center", color=INK)
    names = {"Learned + rescue, delay predicted": "Learned, 100 ms planner", "Fast network": "Learned, fast network",
             "Learned alarm + rescue": "Learned, instant planner*", "Tilt alarm + rescue": "Tilt, instant planner*",
             "Capture alarm + rescue": "Capture, instant planner*", "Push known instantly + rescue": "Push known, instant*",
             "Teacher, instant": "Slow teacher, instant*"}

    ax[1].set_yticks(range(len(order)), [names.get(a, a.replace(" + rescue", "")) for a in order])
    ax[1].tick_params(axis="y", length=0, colors=INK)
    ax[1].set(title="Falls prevented (* = assumes zero planning time)", xlabel=f"Share of {st[order[0]]['n']} falls (%), line = 95% interval", xlim=(0, 72))
    ax[1].grid(axis="x", color=GRID, lw=1); ax[1].set_axisbelow(True)

    # 3. False alarms under shift
    conds = [("Same as\ncalibration", None), ("6-10 kg\npayload", "payload"), ("Slippery\nfloor", "slippery"), ("4x sensor\nnoise", "noisy")]
    for j, (name, (_, c)) in enumerate(SERIES.items()):
        y = [100 * (fc["methods"][name]["0.05"] if s is None else fc["shift"][name][s]["before"])["false_alarm"] for _, s in conds]
        e = [(fc["methods"][name]["0.05"] if s is None else fc["shift"][name][s]["before"])["false_alarm_ci"] for _, s in conds]
        xs = np.arange(4) + (j - 1) * 0.2
        for xi, (lo, hi) in zip(xs, e):
            ax[2].plot([xi, xi], [100 * lo, 100 * hi], color=c, lw=2)
        ax[2].scatter(xs, y, s=64, color=c, edgecolor="white", linewidth=2, zorder=3, label=name.replace("Learned (GRU)", "Learned forecaster"))
    ax[2].axhline(5, color=INK2, lw=1.5, ls=(0, (6, 4)), label="Target (5%)")
    ax[2].set_xticks(range(4), [c for c, _ in conds])
    ax[2].set(title="False alarms when conditions change", ylabel="Safe trials with a false alarm (%)", ylim=(0, 50), xlim=(-0.5, 3.5))
    ax[2].legend(frameon=False, loc="upper left"); ax[2].grid(axis="y", color=GRID, lw=1); ax[2].set_axisbelow(True)
    fig.savefig(ROOT / "results/results.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
