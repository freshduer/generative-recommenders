#!/usr/bin/env python3
"""Plot KV recompute latency from local data.json."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

# Width matches dense-kv-spike; extra height is for the legend above the axes.
FIG_W = 3.4
FIG_H = 3.21

DRAW = (
    ("always", "#B33B3B", "--", "o"),
    ("k8", "#D4893A", "-", "s"),
    ("k32", "#4C8C5C", "-", "D"),
    ("never", "#2C6EAA", "-", "^"),
)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 11,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#888888",
            "grid.linestyle": "--",
            "grid.linewidth": 0.9,
            "grid.alpha": 0.6,
            "axes.axisbelow": True,
            "xtick.bottom": False,
            "ytick.left": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    x = np.asarray(payload["sequence_length"], dtype=np.float64)
    fig, axis = plt.subplots(figsize=(FIG_W, FIG_H))
    for key, color, ls, marker in DRAW:
        item = payload["series"][key]
        ys = np.asarray(item["y"], dtype=np.float64)
        axis.plot(
            x, ys, color=color, lw=2.1, ls=ls, label=item["label"],
            marker=marker, ms=5.2, markeredgecolor="white", markeredgewidth=0.5,
            solid_capstyle="round", solid_joinstyle="round", zorder=3,
        )
    always = np.asarray(payload["series"]["always"]["y"])
    never = np.asarray(payload["series"]["never"]["y"])
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel("Latency (ms)", labelpad=3)
    axis.set_xlim(0.0, 10800)
    axis.set_xticks([0, 2048, 4096, 8192, 10240])
    axis.set_yscale("log")
    ymin = max(float(np.min(never)) * 0.55, 1e-3)
    ymax = float(np.max(always)) * 1.55
    axis.set_ylim(ymin, ymax)
    yticks = [t for t in (0.005, 0.01, 0.1, 1, 10, 20) if ymin * 0.9 <= t <= ymax]
    axis.set_yticks(yticks)
    axis.set_yticklabels([str(int(t)) if t >= 1 else f"{t:g}" for t in yticks])
    axis.minorticks_off()
    # axis.get_xticklabels()[-1].set_ha("right")
    fig.subplots_adjust(left=0.24, right=0.95, top=0.80, bottom=0.155)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.805),
        ncol=2,
        frameon=False,
        handlelength=1.15,
        handletextpad=0.28,
        columnspacing=0.42,
        labelspacing=0.49,
        borderaxespad=0.0,
        fontsize=11,
    )
    png = os.path.join(HERE, "figure.png")
    pdf = os.path.join(HERE, "figure.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
