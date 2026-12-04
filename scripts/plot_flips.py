"""Draw flip rates (share of crops whose class changes after INT8 quantization) per test set and seed."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "ami_results.json").read_text())
ROWS = [("binary", "NE (held-out)", "Moth or not: training region"),
        ("binary", "Western Europe", "Moth or not: Western Europe"),
        ("binary", "Central America", "Moth or not: Central America"),
        ("family", "NE (held-out)", "Family: training region"),
        ("family", "Western Europe", "Family: Western Europe")]
COLOURS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=200)
for seed, colour in COLOURS.items():
    xs, ys = [], []
    for k, (task, test, _) in enumerate(ROWS):
        run = next(r for r in R["runs"] if r["task"] == task and r["seed"] == seed)
        xs.append(100 * run["tests"][test]["flip_rate"])
        ys.append(len(ROWS) - 1 - k + {0: 0.13, 1: 0.0, 2: -0.13}[seed])
    label = f"seed {seed}" + (" (quantization collapsed)" if seed == 1 else "")
    ax.scatter(xs, ys, s=64, color=colour, edgecolor="white", linewidth=2, zorder=3, label=label)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[2] for r in ROWS][::-1], color=TEXT, fontsize=9)
ax.set_xlabel("Crops whose prediction changes after INT8 quantization, % (log scale)", color=MUTED, fontsize=9)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#bdbdbd")
ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
ax.tick_params(axis="y", length=0)
leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5)
for t in leg.get_texts():
    t.set_color(TEXT)
fig.suptitle("8-bit quantization changes 3 to 9 times more predictions outside the training region",
             x=0.01, ha="left", fontsize=10.5, color=TEXT)
fig.text(0.01, 0.01, "AMI-Traps insect crops; MobileNetV2 trained on North-Eastern America; post-training static INT8.",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(ROOT / "assets" / "flip_rates.png", facecolor="white")
print("saved")
