#!/usr/bin/env python3
"""Cumulative request coverage of recency users on three datasets."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

C_GRID = "#dde3ea"
C_UNIFORM = "#8A8A8A"
ORDER = (
    ("kuairand27k", "KuaiRand-27K"),
    ("kuairec", "KuaiRec"),
    ("recflow", "RecFlow"),
)
STYLE = {
    "kuairand27k": ("#2C6EAA", "o"),
    "kuairec": ("#4C8C5C", "D"),
    "recflow": ("#C45C26", "s"),
}
MARKER_AT = {0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0}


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
            "grid.color": C_GRID,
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


def save(fig: plt.Figure, *stems: str) -> str:
    last = ""
    for stem in stems:
        png = os.path.join(HERE, f"{stem}.png")
        pdf = os.path.join(HERE, f"{stem}.pdf")
        fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.08)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
        print(png, flush=True)
        last = png
    plt.close(fig)
    return last


def nearest_mask(x: np.ndarray, targets) -> np.ndarray:
    pick = []
    used = set()
    for target in targets:
        idx = int(np.argmin(np.abs(x - target)))
        if idx not in used:
            pick.append(idx)
            used.add(idx)
    return np.asarray(pick, dtype=np.int64)


def plot_coverage(axis, series: list, *, show_lookback: bool = True) -> list:
    handles = []
    axis.plot(
        [0.0, 100.0],
        [0.0, 100.0],
        color=C_UNIFORM,
        lw=1.15,
        ls=(0, (3.2, 1.8)),
        zorder=1,
    )
    for key, label in ORDER:
        item = next((row for row in series if row["key"] == key), None)
        if item is None:
            continue
        color, marker = STYLE[key]
        oracle = item["oracle"]
        x = np.asarray(oracle["user_pct"], dtype=np.float64)
        y = np.asarray(oracle["request_pct"], dtype=np.float64)
        axis.plot(
            x,
            y,
            color=color,
            lw=2.15,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        if show_lookback:
            lb = item["lookback_rank"]
            axis.plot(
                np.asarray(lb["user_pct"], dtype=np.float64),
                np.asarray(lb["request_pct"], dtype=np.float64),
                color=color,
                lw=1.35,
                ls=(0, (1.6, 1.2)),
                zorder=2,
            )
        pick = nearest_mask(x, MARKER_AT)
        handle = axis.plot(
            x[pick],
            y[pick],
            color=color,
            ls="None",
            marker=marker,
            ms=5.4,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=4,
            label=label,
        )[0]
        handles.append(handle)
    axis.set_xlim(0.0, 100.0)
    axis.set_ylim(0.0, 100.0)
    axis.set_xticks([0, 20, 40, 60, 80, 100])
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_xlabel("Users (%)")
    axis.set_ylabel("Future requests (%)")
    axis.tick_params(axis="x", bottom=True, length=0)
    return handles


def main() -> None:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    series = payload["series"]
    fig, axis = plt.subplots(figsize=(3.70, 3.05))
    handles = plot_coverage(axis, series)
    extra = [
        Line2D([0], [0], color=C_UNIFORM, lw=1.15, ls=(0, (3.2, 1.8))),
        Line2D([0], [0], color="#5A5A5A", lw=1.35, ls=(0, (1.6, 1.2))),
    ]
    fig.subplots_adjust(left=0.155, right=0.97, top=0.80, bottom=0.155)
    fig.legend(
        handles + extra,
        [label for _, label in ORDER] + ["Uniform", "Lookback rank"],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.825),
        ncol=2,
        frameon=False,
        handlelength=1.55,
        handletextpad=0.40,
        columnspacing=1.05,
        borderaxespad=0.0,
        fontsize=9.5,
    )
    save(fig, "figure", "fig_user_skew")


if __name__ == "__main__":
    main()
