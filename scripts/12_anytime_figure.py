"""Analyse experiment 6: print every comparison between the original and the retrained alarm and draw results/anytime.png.

    python scripts/12_anytime_figure.py        # reads results/anytime_test.json and, if present, results/anytime_original800.json

"Unaided" is the walking policy alone on the same walk. The alarms are judged on the unaided walk, where no rescue disturbs them:
  false alarm    any alarm in a walk that did not fall
  warning, one push      only if the first alarm of the walk came after the push; a fall after an earlier alarm counts as not warned
  warning, more pushes   from the first alarming step after the last push before the fall
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
F4, E6 = importlib.import_module("4_figures"), importlib.import_module("11_anytime_test")
from g1guard.calibration import binomial_ci

plt, INK2, GRID = F4.plt, F4.INK2, F4.GRID
NAMES = {"alone": ("Policy alone", "#f47230"), "original": ("Original alarm", "#00b894"), "retrained": ("Retrained alarm", "#257de0"),
         "told": ("Told of every push", "#8a8f98")}
LABELS = {"late@0.0": "usual\ntime", "late@2.5": "2.5 s\nlater", "late@5.0": "5 s\nlater", "late@10.0": "10 s\nlater",
          "both@0.3": "two,\n0.3 s", "both@1.0": "two,\n1 s", "both@2.5": "two,\n2.5 s", "six": "six,\n2.5 s", "none": "no\npush"}
USABLE = 15        # steps: 0.3 s
MIN_WALKS = 20     # the figure leaves out rates based on fewer walks; the printout never does


def rate(k, n):
    """(count, of, percent, low, high); the last three are nan when there is nothing to count."""
    k, n = int(k), int(n)
    return (k, n, 100 * k / n, *(100 * x for x in binomial_ci(k, n))) if n else (k, n, *[float("nan")] * 3)


def show(r):
    return f"{r[0]}/{r[1]} = {r[2]:.1f}% [{r[3]:.1f}, {r[4]:.1f}]" if r[1] else "0/0"


def paired(a, b):
    """Exact paired test on two yes/no outcomes of the same walks: (only a, only b, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u, v = int((a & ~b).sum()), int((~a & b).sum())
    return u, v, float(binomtest(u, u + v).pvalue) if u + v else 1.0


def warning_steps(fall, first, on, pushes):
    """Steps between a useful alarm and the fall, or -1 if there was none. See the top of this file."""
    if len(pushes) == 1:
        return fall - first if pushes[0] <= first < fall else -1
    start = max([p for p in pushes if p < fall], default=0)
    hit = next((max(s, start) for s, stop in on if stop > start), -1)
    return fall - hit if 0 <= hit < fall else -1


def alarm_stats(walks):
    """walks: (unaided fall step or -1, first alarm step or -1, spans of alarming steps, push steps) per walk."""
    lead = np.array([warning_steps(*w) for w in walks if w[0] >= 0])
    safe = [w[1] >= 0 for w in walks if w[0] < 0]
    return {"false": rate(sum(safe), len(safe)), "warned": rate((lead >= USABLE).sum(), len(lead)),
            "median": 0.02 * float(np.median(lead[lead >= 0])) if (lead >= 0).any() else float("nan"),
            "missed": int((lead < 0).sum())}


def analyse(D):
    """Every statistic, per condition."""
    seeds, out = [str(D["seed0"] + i) for i in range(D["n"])], {}
    for kind in E6.KINDS:
        W = {arm: [D["arms"][arm][kind][s] for s in seeds] for arm in E6.ARMS}
        up = {arm: np.array([r["fall"] < 0 for r in rows]) for arm, rows in W.items()}
        base = up["alone"]
        out[kind] = {
            "up": {a: rate(x.sum(), len(x)) for a, x in up.items()},
            "prevented": {a: rate((~base & up[a]).sum(), (~base).sum()) for a in up if a != "alone"},
            "caused": {a: rate((base & ~up[a]).sum(), base.sum()) for a in up if a != "alone"},
            "retrained vs original": paired(up["retrained"], up["original"]), "told vs retrained": paired(up["told"], up["retrained"]),
            "alarm": {a: alarm_stats([(r["fall"], r["open"][a]["first"], r["open"][a]["on"], r["pushes"]) for r in W["alone"]])
                      for a in E6.ALARMS},
            "rescues": {a: float(np.mean([len(r["rescues"]) for r in W[a]])) for a in up if a != "alone"},
            # until its first alarm a helped walk is the unaided walk, so both must sound at the same step
            "inconsistent": sum(r["alarm"] != b["open"][a]["first"] for a in E6.ALARMS for r, b in zip(W[a], W["alone"]))}
    return out


def report(S, alpha):
    for kind, s in S.items():
        print(f"\n== {LABELS[kind].replace(chr(10), ' ')} ({kind})")
        for a, r in s["up"].items():
            extra = "" if a == "alone" else (f"   falls prevented {show(s['prevented'][a])}   caused {show(s['caused'][a])}"
                                             f"   rescues per walk {s['rescues'][a]:.2f}")
            print(f"{NAMES[a][0]:19s} still up {show(r)}{extra}")
        for name in ("retrained vs original", "told vs retrained"):
            u, v, p = s[name]
            print(f"{name}: survives only with the first {u}, only with the second {v}, p={p:.1e}")
        for a, r in s["alarm"].items():
            print(f"{NAMES[a][0]:19s} false alarms on safe walks {show(r['false'])} (target {100 * alpha:g}%)" + ("" if not r["warned"][1] else
                  f"   warned at least 0.3 s ahead {show(r['warned'])}, median warning {r['median']:.2f} s, no useful alarm {r['missed']}"))
        if s["inconsistent"]:
            print(f"CHECK: {s['inconsistent']} walks where the alarm differs between the unaided and the helped walk before any help")


def verdict(S):
    """The three points fixed in advance in 11_anytime_test.py."""
    print("\n== Fixed in advance")
    for kind, name in (("late@10.0", "main question, 10 s later"), ("late@0.0", "usual time")):
        u, v, p = S[kind]["retrained vs original"]
        print(f"{name}: survives only with the retrained alarm {u}, only with the original {v}, p={p:.1e}")
    for a in E6.ALARMS:
        k, n = (sum(S[kind]["alarm"][a]["false"][i] for kind in E6.SINGLE) for i in (0, 1))
        print(f"{NAMES[a][0]}: false alarms with one push, all four times together {show(rate(k, n))}")
    for a in ("original", "retrained", "told"):
        k, n = (sum(S[kind]["prevented"][a][i] for kind in E6.SINGLE) for i in (0, 1))
        print(f"{NAMES[a][0]}: falls prevented with one push, all four times together {show(rate(k, n))}")


def original800(D):
    """The first test's trials. The unaided walks are the stored ones."""
    stored = json.loads((ROOT / "results/rescue_fast.json").read_text())["arms"]
    seeds = [str(D["seed0"] + i) for i in range(D["n"])]
    if not all(s in stored["Walking policy alone"] for s in seeds):
        sys.exit("--original800: these seeds are not in results/rescue_fast.json")
    W = {a: D["arms"][a][E6.FIRST_TEST] for a in ("original", "retrained")}
    base = np.array([stored["Walking policy alone"][s]["fall"] for s in seeds])
    up = {a: np.array([W[a][s]["fall"] < 0 for s in seeds]) for a in W}
    print(f"\n== First test's {D['n']} trials")
    print(f"original alarm against the stored run: {len(E6.mismatches(W['original'], stored['Fast network']))} trials differ")
    for a in W:
        # the helped walk equals the unaided one until its first alarm, so that alarm can be judged against the unaided fall
        r = alarm_stats([(f, W[a][s]["alarm"], [], W[a][s]["pushes"]) for f, s in zip(base.tolist(), seeds)])
        print(f"{NAMES[a][0]:16s} falls prevented {show(rate((up[a] & (base >= 0)).sum(), (base >= 0).sum()))}"
              f"   caused {show(rate((~up[a] & (base < 0)).sum(), (base < 0).sum()))}   false alarms {show(r['false'])}"
              f"   warned at least 0.3 s ahead {show(r['warned'])}, median {r['median']:.2f} s")
    u, v, p = paired(up["retrained"], up["original"])
    print(f"retrained vs original: survives only with the first {u}, only with the second {v}, p={p:.1e}")


def usual_time(D, first):
    """The usual push time, from the sealed test and the first test's walks together."""
    stored, rows = json.loads((ROOT / "results/rescue_fast.json").read_text())["arms"]["Walking policy alone"], []
    for base, arms, kind in ((D["arms"]["alone"]["late@0.0"], D["arms"], "late@0.0"), (stored, first["arms"], E6.FIRST_TEST)):
        for s, o in arms["original"][kind].items():
            n = arms["retrained"][kind][s]
            rows.append((base[s]["fall"], o["fall"], n["fall"], o["alarm"], n["alarm"]))
    base, fo, fn, ao, an = np.array(rows).T
    fell, late = base >= 0, (base >= 0) & (ao >= 0) & (an - ao >= 6)
    print(f"\n== Usual push time, both sets together: {len(rows)} walks")
    for a, f, al in (("original", fo, ao), ("retrained", fn, an)):
        print(f"{NAMES[a][0]:16s} falls prevented {show(rate((fell & (f < 0)).sum(), fell.sum()))}"
              f"   false alarms {show(rate((~fell & (al >= 0)).sum(), (~fell).sum()))}   saves {(late & (f < 0)).sum()} of the {late.sum()} falls below")
    u, v, p = paired(fn < 0, fo < 0)
    print(f"retrained vs original: survives only with the first {u}, only with the second {v}, p={p:.1e}")
    print(f"the retrained alarm is earlier in {(fell & (an < ao)).sum()} of {fell.sum()} falls and at least 0.12 s later in {late.sum()}")


def draw(S, alpha, path):
    fig = plt.figure(figsize=(14, 9))
    ax = [fig.add_axes([x, y, 0.42, 0.36]) for y in (0.56, 0.07) for x in (0.055, 0.555)]

    def points(a, kinds, arms, get):
        for j, arm in enumerate(arms):
            rows = [get(S[k], arm) for k in kinds]
            use = [i for i, r in enumerate(rows) if r[1] >= MIN_WALKS]
            x = np.array(use) + (j - (len(arms) - 1) / 2) * 0.18
            c = NAMES[arm][1]
            a.vlines(x, [rows[i][3] for i in use], [rows[i][4] for i in use], color=c, lw=1.8)
            a.scatter(x, [rows[i][2] for i in use], s=52, color=c, edgecolor="white", linewidth=1.2, zorder=3, clip_on=False)
        for i, k in enumerate(kinds):
            if get(S[k], arms[0])[1] < MIN_WALKS:
                a.text(i, 0.97, "too few\nwalks", transform=a.get_xaxis_transform(), ha="center", va="top", color=INK2, fontsize=8)
        a.set_xticks(range(len(kinds)), [LABELS[k] for k in kinds])
        a.set_xlim(-0.6, len(kinds) - 0.4)
        a.tick_params(axis="x", length=0)
        a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
        if len(kinds) > 4:
            for x in [3.5] + [7.5] * (len(kinds) > 8):       # one push | several | none
                a.axvline(x, color=GRID, lw=1)

    pushed, helped = [k for k in E6.KINDS if k != "none"], [a for a in NAMES if a != "alone"]
    points(ax[0], pushed, helped, lambda s, a: s["prevented"][a])
    ax[0].set(title="Falls prevented", ylabel="Share of unaided falls (%)", ylim=(0, 102))
    points(ax[1], E6.KINDS, list(NAMES), lambda s, a: s["up"][a])
    ax[1].set(title="Still standing at the end", ylabel="Share of walks (%)", ylim=(0, 104))
    points(ax[2], E6.KINDS, list(E6.ALARMS), lambda s, a: s["alarm"][a]["false"])
    ax[2].axhline(100 * alpha, color=INK2, lw=1.3, ls=(0, (6, 4)))
    ax[2].set(title=f"False alarms in walks that were safe unaided (dashed: {100 * alpha:g}% target)", ylabel="Share of safe walks (%)")
    ax[2].set_ylim(0, max(12, 1.1 * ax[2].dataLim.y1))
    points(ax[3], E6.SINGLE, list(E6.ALARMS), lambda s, a: s["alarm"][a]["warned"])
    ax[3].set(title="Falls warned at least 0.3 s ahead, one push", ylabel="Share of unaided falls (%)", ylim=(0, 102))
    dots = [plt.Line2D([], [], color=c, marker="o", ms=7, mec="white", lw=1.8, label=name) for name, c in NAMES.values()]
    fig.legend(handles=dots, frameon=False, loc="upper left", bbox_to_anchor=(0.045, 0.995), ncols=4)
    fig.text(0.975, 0.977, "Lines: 95% intervals", ha="right", va="center", color=INK2)
    fig.savefig(path, dpi=140, facecolor="white")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, default=ROOT / "results/anytime_test.json")
    ap.add_argument("--original800", type=Path, default=ROOT / "results/anytime_original800.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/anytime.png")
    a = ap.parse_args()
    D = json.loads(a.test.read_text())
    S = analyse(D)
    report(S, D["alpha"])
    verdict(S)
    if a.original800.exists():
        first = json.loads(a.original800.read_text())
        original800(first)
        usual_time(D, first)
    draw(S, D["alpha"], a.out)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
