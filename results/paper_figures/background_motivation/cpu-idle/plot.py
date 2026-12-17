#!/usr/bin/env python3
"""Motivation: at the 30 ms-SLO max QPS, an 8-GPU 9684X node leaves most CPU idle."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

C_GRID = "#dde3ea"
STYLE = {
    "kuairand": "#2C6EAA",
    "kuairec": "#4C8C5C",
    "recflow": "#C45C26",
}


# Short strip; width sits between the original 5.25 and the too-wide 6.80.
FIG_W = 5.80
FIG_H = 1.92


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 13,
            "axes.titlesize": 13,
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
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    style()
    d = json.load(open(os.path.join(HERE, "replay.json")))
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    names = {"kuairand": "KuaiRand", "kuairec": "KuaiRec", "recflow": "RecFlow"}
    for ds in d["datasets"]:
        t = np.asarray([r["t"] for r in ds["series"]])
        y = np.asarray([r["node_cpu_pct"] for r in ds["series"]])
        ax.plot(
            t,
            y,
            color=STYLE[ds["key"]],
            lw=1.4,
            label=names[ds["key"]],
        )
    ax.set_xlim(0, max(r["t"] for ds in d["datasets"] for r in ds["series"]))
    ax.set_ylim(0, 24)
    ax.set_xlabel("Time in the peak-hour window (s)")
    ax.set_ylabel("CPU Util (%)")
    ax.yaxis.set_label_coords(-0.074, 0.38)
    leg = ax.legend(
        loc="upper center",
        ncol=3,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.15,
        borderaxespad=0.15,
    )
    for handle in leg.legend_handles:
        handle.set_linewidth(2.0)
    fig.subplots_adjust(left=0.098, right=0.985, top=0.93, bottom=0.29)
    for stem in ("figure",):
        fig.savefig(os.path.join(HERE, f"{stem}.png"), dpi=300)
        fig.savefig(os.path.join(HERE, f"{stem}.pdf"))
    figs = os.path.abspath(os.path.join(HERE, "..", "..", "dense-method", "figs"))
    os.makedirs(figs, exist_ok=True)
    fig.savefig(os.path.join(figs, "fig_cpu_idle.png"), dpi=300)
    fig.savefig(os.path.join(figs, "fig_cpu_idle.pdf"))
    print(os.path.join(figs, "fig_cpu_idle.pdf"))


if __name__ == "__main__":
    main()
