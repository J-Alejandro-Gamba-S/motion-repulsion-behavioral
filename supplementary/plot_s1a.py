"""Recreate the standalone S1A panel from published aggregate statistics."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
table = pd.read_csv(root / "S1A.csv")
participants = pd.read_csv(root.parent / "data/experiment_1/comparison.csv")
np.testing.assert_allclose(table.SEM, table.SD / np.sqrt(table.N))
fig, axes = plt.subplots(1, 4, figsize=(15, 6), sharey=True)
fig.text(0.5, 0.001, "Category", ha="center", fontsize=16, fontweight="bold")
colors = ["#a6cee3", "#1f78b4", "#08519c", "#08306b"]
for ax, color, (load, group) in zip(axes, colors, table.groupby("Load", sort=False)):
    bars = group[group.Category != "All"]
    total = group[group.Category == "All"].iloc[0]
    accuracy = participants.loc[participants.Experiment == load, "accuracy"] * 100
    np.testing.assert_allclose([total.N, total.Mean, total.SEM],
                               [accuracy.count(), accuracy.mean(), accuracy.sem()])
    assert total.Trials == bars.Trials.sum()
    counts = bars.Trials.astype(str)
    label = counts.iloc[0] + " each" if counts.nunique() == 1 else "/".join(counts)
    ax.bar(bars.Category, bars.Mean, yerr=bars.SEM, color=color, capsize=5)
    ax.text(.5, .92, load, fontsize=18, fontweight="bold", color=color,
            ha="center", va="bottom", transform=ax.transAxes)
    ax.set_ylim(50, 100)
    ax.axhline(total.Mean, color="red", linestyle="--", label=f"Mean ({total.Mean:.2f}%)")
    ax.text((len(bars)-1)/2, 85, "n=" + label, fontsize=14, fontweight="bold", ha="center")
    ax.legend(fontsize=14, bbox_to_anchor=(1, .87))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")
    ax.tick_params(bottom=False, left=False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#EEEEEE")
    ax.set_xticks(range(len(bars)), bars.Category, rotation=45, fontsize=12, fontweight="bold")
    ticks = list(range(50, 101, 10))
    ax.set_yticks(ticks, [f"{v}%" for v in ticks], fontsize=12, fontweight="bold")
axes[0].set_ylabel("Mean Accuracy (%) & SEM", fontsize=14, fontweight="bold")
plt.subplots_adjust(left=.1, right=.9, top=.85, bottom=.15)
fig.savefig(sys.argv[1], dpi=300)
