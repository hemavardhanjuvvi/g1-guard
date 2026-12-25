"""Analyse experiment 5: print the statistics quoted in DESIGN.md and draw results/repeated.png."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
F4, E5 = importlib.import_module("4_figures"), importlib.import_module("8_repeated_pushes")
from g1guard.calibration import binomial_ci

plt, INK2, GRID = F4.plt, F4.INK2, F4.GRID
NAMES = {"Walking policy alone": ("Policy alone", "#f47230"), "Learned + rescue, delay predicted": ("100 ms planner", "#00b894"),
         "Fast network": ("Fast network", "#257de0")}
KNOWN = "Fast network, push known"


def load(study):
    D = json.loads((ROOT / f"results/repeated_{study}.json").read_text())
    seeds = [str(D["seed0"] + i) for i in range(D["n"])]
    get = lambda arm, kind, key="fall": [D["arms"][arm][kind][s][key] for s in seeds]
    return seeds, get


def rate(k, n):
    return 100 * k / n, *(100 * x for x in binomial_ci(int(k), int(n)))


def pairs():
    """Walks where the arm survives each push alone: how often does the pair still bring it down?"""
    _, get = load("pairs")
    out = {}
    for arm in NAMES:
        ok1 = np.array(get(arm, "first")) < 0
        for g in E5.GAPS:
            ok2, both = np.array(get(arm, f"second@{g}")) < 0, np.array(get(arm, f"both@{g}")) < 0
            easy = ok1 & ok2
            out[arm, g] = {"both": rate(both.sum(), len(both)), "each alone": 100 * easy.mean(),
                           "interaction": rate((easy & ~both).sum(), easy.sum()), "n": (int((easy & ~both).sum()), int(easy.sum()))}
            print(f"{NAMES[arm][0]:15s} gap {g:<4} first ok {100 * ok1.mean():3.0f}%  second ok {100 * ok2.mean():3.0f}%  each ok {100 * easy.mean():3.0f}%"
                  f"  pair ok {out[arm, g]['both'][0]:3.0f}%  falls only as a pair {out[arm, g]['n']}  = {out[arm, g]['interaction'][0]:.0f}%")
    for g in E5.GAPS:
        a, b = (np.array(get(x, f"both@{g}")) < 0 for x in ("Fast network", "Learned + rescue, delay predicted"))
        u, v = int((a & ~b).sum()), int((~a & b).sum())
        print(f"gap {g}: network vs planner {u}:{v} p={binomtest(u, u + v).pvalue:.1e}")
    return out


def endurance():
    from g1guard.sim import sample_scenario
    seeds, get = load("endurance")
    first = np.array([sample_scenario(int(s)).push_time for s in seeds])
    out = {}
    for arm in NAMES:
        fall = np.array(get(arm, "six"))
        t = np.where(fall < 0, np.inf, fall * 0.02)
        ends = [first + E5.EVERY * (i + 1) if i < E5.N_PUSH - 1 else np.full(len(first), np.inf) for i in range(E5.N_PUSH)]
        alive = [int((t >= first).sum())] + [int((t >= e).sum()) for e in ends]     # still up when the next push comes
        out[arm] = [rate(a, len(fall)) for a in alive]
        print(f"{NAMES[arm][0]:15s} still up after 0..6 pushes: {alive}   survived each push: "
              + " ".join(f"{100 * b / a:.0f}%" for a, b in zip(alive, alive[1:]) if a))
        idle, resc = np.array(get(arm, "none")), get(arm, "none", "rescues")
        minutes = sum(f if f >= 0 else s for f, s in zip(idle, get(arm, "none", "steps"))) * 0.02 / 60
        print(f"{'':15s} no pushes: {int((idle >= 0).sum())} falls, {sum(map(len, resc))} needless rescues in {minutes:.0f} min of walking"
              f" ({np.mean([len(r) > 0 for r in resc]) * 100:.1f}% of walks)")
    u, v = (int(((np.array(get(a, "six")) < 0) & ~(np.array(get(b, "six")) < 0)).sum()) for a, b in
            (("Fast network", "Learned + rescue, delay predicted"), ("Learned + rescue, delay predicted", "Fast network")))
    print(f"all six: network vs planner {u}:{v} p={binomtest(u, u + v).pvalue:.1e}")
    return out


def timing():
    """One push at different times: is it the alarm or the rescue that gets worse?"""
    _, get = load("timing")
    out = {}
    for kind in [f"late@{t}" for t in E5.LATER] + ["both@2.5", "six"]:
        up = {a: np.array(get(a, kind)) < 0 for a in ("Walking policy alone", "Fast network", KNOWN)}
        base, net, known = up.values()
        u, v = int((known & ~net).sum()), int((~known & net).sum())
        for a, x in up.items():
            out[a, kind] = rate(x.sum(), len(x))
        print(f"{kind:9s} survived: alone {base.mean() * 100:.0f}%  network {net.mean() * 100:.0f}%  network, push known {known.mean() * 100:.0f}%"
              f"   falls prevented {(~base & net).sum()}/{(~base).sum()} = {100 * (~base & net).sum() / (~base).sum():.0f}%"
              f", push known {100 * (~base & known).sum() / (~base).sum():.0f}%   known vs alarm {u}:{v} p={binomtest(u, u + v).pvalue:.1e}")
    a, b = (np.array(get("Fast network", f"late@{t}")) < 0 for t in (E5.LATER[0], E5.LATER[-1]))
    u, v = int((a & ~b).sum()), int((~a & b).sum())
    print(f"network, usual time vs 10 s later {u}:{v} p={binomtest(u, u + v).pvalue:.1e}")
    return out


def main():
    P, E, T = pairs(), endurance(), timing()
    fig = plt.figure(figsize=(14, 4.8))
    ax = [fig.add_axes([x, 0.14, 0.26, 0.74]) for x in (0.05, 0.38, 0.71)]
    def line(a, v, c, name, **kw):
        v = np.array(v)
        a.plot(range(len(v)), v[:, 0], color=c, lw=2, marker="o", ms=7, mec="white", label=name, **kw)
        a.vlines(range(len(v)), v[:, 1], v[:, 2], color=c, lw=1.5)

    for arm, (name, c) in NAMES.items():
        line(ax[1], [P[arm, g]["both"] for g in E5.GAPS], c, name)
        line(ax[2], E[arm], c, name)
        if (arm, "six") in T:
            line(ax[0], [T[arm, f"late@{t}"] for t in E5.LATER], c, name)
    line(ax[0], [T[KNOWN, f"late@{t}"] for t in E5.LATER], "#8a8f98", "Fast network, told of the push", ls="--")
    ax[0].set_xticks(range(len(E5.LATER)), ["Usual", *(f"+{t:g} s" for t in E5.LATER[1:])])
    ax[0].set(title="One push, arriving later in the walk", ylabel="Still standing (% of walks)", xlabel="When the push comes", ylim=(0, 102))
    ax[1].set_xticks(range(len(E5.GAPS)), [f"{g:g}" for g in E5.GAPS])
    ax[1].set(title="Two pushes", xlabel="Time between them (s)", ylim=(0, 102))
    ax[2].set(title=f"One push every {E5.EVERY:g} s", xlabel="Pushes so far", ylim=(0, 102))
    for a in ax:
        a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
    ax[0].legend(frameon=False, loc="lower left"); ax[2].legend(frameon=False, loc="upper right")
    fig.savefig(ROOT / "results/repeated.png", dpi=140, facecolor="white")


if __name__ == "__main__":
    main()
