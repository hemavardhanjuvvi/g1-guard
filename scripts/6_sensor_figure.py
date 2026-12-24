"""Draw results/sensor_faults.png from results/sensor_faults.json."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
F4 = importlib.import_module("4_figures")   # shared style
plt, INK2, GRID = F4.plt, F4.INK2, F4.GRID

LABELS = {"none": "Healthy", "all_x2": "All x2", "all_x4": "All x4", "imu_x4": "IMU x4", "encoders_x4": "Encoders\nx4",
          "all_x4_midwalk": "All x4\nmid-walk", "all_x3": "All x3", "gyro_x4": "Gyro x4", "all_x3_midwalk": "All x3\nmid-walk",
          "tilt_bias": "IMU 4°\noff level", "all_x6": "All x6\n(flagged)"}
ARMS = {"Fixed": ("Original threshold", "#f47230"), "Fixed, worst case": ("One stricter threshold", "#00b894"),
        "Adaptive": ("Adaptive threshold", "#257de0")}


def main():
    D = json.loads((ROOT / "results/sensor_faults.json").read_text())["methods"]["Learned (GRU)"]["conditions"]
    fig = plt.figure(figsize=(13, 8))
    for row, (key, title, ylabel, top) in enumerate((
            ("false_alarm", "False alarms: safe walks that raised an alarm", "Safe trials (%)", 20),
            ("warned", "Useful warnings: falls warned at least 0.3 s ahead", "Falls (%)", 100))):
        ax = fig.add_axes([0.06, 0.57 - 0.5 * row, 0.92, 0.38])
        for j, (arm, (label, c)) in enumerate(ARMS.items()):
            for i, cond in enumerate(LABELS):
                r, x = D[cond][arm], i + (j - 1) * 0.2
                v, (lo, hi) = 100 * r[key], r[key + "_ci"]
                if v > top:     # off the scale: say so instead of squeezing every other point
                    ax.text(i + (j - 1) * 0.32, top * 0.985, f"{v:.0f}%\n▲", ha="center", va="top", color=F4.INK, fontsize=8)
                    continue
                ax.plot([x, x], [100 * lo, min(top, 100 * hi)], color=c, lw=2)
                ax.scatter(x, v, s=44, color=c, edgecolor="white", linewidth=1, zorder=3, label=label if i == 0 else None)
        if key == "false_alarm":
            ax.axhline(5, color=INK2, lw=1.5, ls=(0, (6, 4)), label="Target (5%)")
            ax.legend(frameon=False, loc="upper left", ncols=4)
        for x in (5.5, 9.5):
            ax.axvline(x, color=GRID, lw=1.5)
        if row == 0:
            for x, t in ((2.5, "calibrated"), (7.5, "not calibrated"), (10, "out of range")):
                ax.text(x, top * (0.82 if x < 10 else 0.72), t, ha="center", color=INK2, fontsize=9)
        ax.set(title=title, ylabel=ylabel, ylim=(0, top), xlim=(-0.5, 10.5))
        ax.set_xticks(range(11), list(LABELS.values())); ax.tick_params(length=0)
        ax.set_yticks(range(0, top + 1, top // 4 if top == 20 else 20))
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    fig.savefig(ROOT / "results/sensor_faults.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
