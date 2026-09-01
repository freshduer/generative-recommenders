#!/usr/bin/env python3
"""Plot Δ→angle and angle→fidelity as two paper figures from local data.json."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

# Match emb-dense-update: native textwidth so LaTeX does not shrink type.
FIG_W = 7.16
FIG_H = 3.52
LEGEND_FS = 16

STYLE = {
    "kuairec": ("#2C6EAA", "o"),
    "kuairand": ("#C45C26", "s"),
    "recflow": ("#4C8C5C", "D"),
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 13,
            "axes.titlesize": 17,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 11,
            "legend.fontsize": 16,
            "axes.linewidth": 1,
            "axes.edgecolor": "black",
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#dde3ea",
            "grid.linewidth": 0.45,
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


def save(fig: plt.Figure, stem: str) -> str:
    png = os.path.join(HERE, f"{stem}.png")
    pdf = os.path.join(HERE, f"{stem}.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png)
    return png


def top_legend(fig: plt.Figure, handles: Sequence, labels: Sequence[str]) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.542, 0.855),
        ncol=len(labels),
        frameon=False,
        handlelength=1.55,
        handletextpad=0.32,
        columnspacing=1.35,
        borderaxespad=0.0,
        fontsize=LEGEND_FS,
        markerscale=1.15,
    )


def draw_delta(series: List[Dict[str, Any]]) -> str:
    fig, axis = plt.subplots(figsize=(FIG_W, FIG_H))
    handles: List[Line2D] = []
    labels: List[str] = []
    xmax = 0.0
    ymax = 0.0
    for item in series:
        color, marker = STYLE[item["key"]]
        delta = item["delta"]
        x = np.asarray(delta["delta"], dtype=np.float64)
        y = np.asarray(delta["angle"], dtype=np.float64)
        lo = np.asarray(delta["p25"], dtype=np.float64)
        hi = np.asarray(delta["p75"], dtype=np.float64)
        axis.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0, zorder=1)
        line = axis.plot(
            x,
            y,
            color=color,
            lw=1.75,
            marker=marker,
            ms=6.2,
            markeredgecolor="white",
            markeredgewidth=0.55,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            label=item["label"],
        )[0]
        handles.append(line)
        labels.append(item["label"])
        xmax = max(xmax, float(x.max()))
        ymax = max(ymax, float(hi.max()), float(y.max()))
    axis.set_xlim(0.0, xmax * 1.08)
    axis.set_ylim(0.0, ymax * 1.10)
    axis.set_xlabel(r"Item embedding change $\Delta$")
    axis.set_ylabel("User-vector angle (deg)")
    fig.subplots_adjust(left=0.09, right=0.995, top=0.82, bottom=0.17)
    top_legend(fig, handles, labels)
    return save(fig, "delta")


def draw_fidelity(series: List[Dict[str, Any]]) -> str:
    fig, axis = plt.subplots(figsize=(FIG_W, FIG_H))
    handles: List[Line2D] = []
    labels: List[str] = []
    xmax = 0.0
    ymin = 1.0
    for item in series:
        color, marker = STYLE[item["key"]]
        fid = item["fidelity"]
        x = np.asarray(fid["angle"], dtype=np.float64)
        y = np.asarray(fid["ndcg50"], dtype=np.float64)
        line = axis.plot(
            x,
            y,
            color=color,
            lw=1.75,
            marker=marker,
            ms=5.4,
            markevery=max(1, len(x) // 8),
            markeredgecolor="white",
            markeredgewidth=0.5,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            label=item["label"],
        )[0]
        handles.append(line)
        labels.append(item["label"])
        xmax = max(xmax, float(x.max()))
        ymin = min(ymin, float(y.min()))
    axis.set_xlim(0.0, xmax * 1.04)
    axis.set_ylim(0.0, 1.02)
    axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_xlabel("User-vector angle (deg)")
    axis.set_ylabel("Ranking fidelity  (NDCG@50)")
    fig.subplots_adjust(left=0.11, right=0.995, top=0.82, bottom=0.17)
    top_legend(fig, handles, labels)
    return save(fig, "fidelity")


def main() -> None:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    series: List[Dict[str, Any]] = payload["series"]
    draw_delta(series)
    draw_fidelity(series)


if __name__ == "__main__":
    main()
