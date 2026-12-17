#!/usr/bin/env python3
"""Requests per user, ranked from the heaviest user, peak 180-min window.

Zoomed to the first 1,000 users so the head is readable. The 1,000th
KuaiRand user still has 46 requests; RecFlow and KuaiRec have already
fallen to a handful.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
RANK = os.path.join(HERE, "rank_freq.json")
# Bottom-right subfigure at 0.49\linewidth. Same canvas as the L3 panel.
FIGSIZE = (3.43, 1.74)
XMAX = 1000
ORDER = (
    ("kuairand27k", "#2C6EAA", "KuaiRand"),
    ("kuairec", "#4C8C5C", "KuaiRec"),
    ("recflow", "#C45C26", "RecFlow"),
)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "black",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#888888",
            "grid.linestyle": "--",
            "grid.linewidth": 0.9,
            "grid.alpha": 0.6,
            "axes.axisbelow": True,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "legend.frameon": False,
        }
    )


def main() -> None:
    style()
    payload = json.load(open(RANK))
    by_key = {item["key"]: item for item in payload["series"]}
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for key, color, label in ORDER:
        item = by_key[key]
        x = np.asarray(item["rank"], dtype=np.float64)
        y = np.asarray(item["visits"], dtype=np.float64)
        keep = x <= XMAX
        ax.plot(x[keep], y[keep], color=color, lw=2.4, label=label, solid_capstyle="butt")
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xticklabels(["0", "250", "500", "750", "1000"])
    labels = ax.get_xticklabels()
    labels[0].set_ha("left")
    labels[-1].set_ha("right")
    ax.set_ylim(0, 260)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("User Index")
    ax.set_ylabel("Req. Per User")
    ax.tick_params(axis="x", pad=1.5)
    ax.xaxis.labelpad = -1
    ax.yaxis.set_label_coords(-0.17, 0.38)
    ax.legend(
        loc="upper right",
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.22,
        borderaxespad=0.2,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.21, right=0.99, top=0.97, bottom=0.22)

    stems = [os.path.join(HERE, "fig_user_value")]
    figs = os.path.abspath(os.path.join(HERE, "..", "..", "dense-method", "figs"))
    os.makedirs(figs, exist_ok=True)
    stems.append(os.path.join(figs, "fig_user_value"))
    for stem in stems:
        fig.savefig(stem + ".png", dpi=300)
        fig.savefig(stem + ".pdf")
        print(stem + ".pdf", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
