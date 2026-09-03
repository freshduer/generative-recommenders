#!/usr/bin/env python3
"""KuaiRand-27K latency: naive vs prewarm+SWR vs no dense update.

Top panel is the request mix (new-user prefills included). Bottom panel is
the KV-append path, where same-GPU warming is amortized over the hour and
then falls back to the idle kernel.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
FIG_W = 3.4
FIG_H = 4.15

C_NAIVE = "#B33B3B"
C_SWR = "#2C6EAA"
C_NONE = "#5A5A5A"
C_UPDATE = "#6E6E6E"
C_GRID = "#dde3ea"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": C_GRID,
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "xtick.bottom": False,
            "ytick.left": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def causal_smooth(
    values: np.ndarray,
    time_min: np.ndarray,
    publish_times: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    smoothed = values.copy()
    reset_indices = {
        int(np.searchsorted(time_min, update_min)) for update_min in publish_times
    }
    for index in range(1, len(values)):
        if index in reset_indices:
            smoothed[index] = values[index]
        else:
            smoothed[index] = alpha * values[index] + (1.0 - alpha) * smoothed[index - 1]
    return smoothed


def series_xy(payload: dict, key: str, publish: np.ndarray, field: str, smooth: bool):
    timeline = payload["series"][key]["timeline"]
    time_h = np.asarray(timeline["time_min"], dtype=np.float64) / 60.0
    latency = np.asarray(timeline[field], dtype=np.float64)
    if smooth:
        latency = causal_smooth(latency, time_h, publish)
    return time_h, latency


def plot_swr_and_none(
    axis, payload, publish, field: str, smooth: bool, fill: bool = False
) -> None:
    t_none, y_none = series_xy(payload, "no_update", publish, field, smooth)
    t_swr, y_swr = series_xy(payload, "prewarm10s_swr", publish, field, smooth)
    if fill:
        axis.fill_between(t_swr, y_none, y_swr, color=C_SWR, alpha=0.16, linewidth=0, zorder=3)
    axis.plot(
        t_none,
        y_none,
        color=C_NONE,
        lw=2.4,
        ls=(0, (1.4, 1.15)),
        marker="o",
        markevery=15,
        ms=3.8,
        markerfacecolor="white",
        markeredgecolor=C_NONE,
        markeredgewidth=1.05,
        zorder=4,
        solid_capstyle="round",
    )
    axis.plot(
        t_swr,
        y_swr,
        color=C_SWR,
        lw=2.15,
        zorder=5,
        solid_capstyle="round",
        solid_joinstyle="round",
    )


def mark_updates(axis, publish, fontsize: int = 11) -> None:
    for update_min in publish:
        axis.axvline(update_min, color=C_UPDATE, lw=1.45, ls=(0, (2.5, 2)), zorder=3)
        axis.text(
            update_min,
            1.012,
            "Update",
            transform=axis.get_xaxis_transform(),
            fontsize=fontsize,
            color=C_UPDATE,
            ha="center",
            va="bottom",
            clip_on=False,
        )


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    publish = (
        np.asarray(
            payload["series"]["naive"]["timeline"]["publish_times_min"],
            dtype=np.float64,
        )
        / 60.0
    )

    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(FIG_W, FIG_H),
        sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.22},
    )

    t_naive, y_naive = series_xy(payload, "naive", publish, "mean_latency_ms", True)
    t_swr, y_swr = series_xy(payload, "prewarm10s_swr", publish, "mean_latency_ms", True)
    top.fill_between(t_naive, 0.0, y_naive, color=C_NAIVE, alpha=0.10, linewidth=0, zorder=2)
    top.plot(
        t_swr,
        y_swr,
        color=C_SWR,
        lw=2.15,
        zorder=5,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    top.plot(
        t_naive,
        y_naive,
        color=C_NAIVE,
        lw=2.15,
        zorder=6,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    mark_updates(top, publish, fontsize=11)
    xmax_h = float(payload["window_min"]) / 60.0
    top.set_xlim(0.0, xmax_h)
    top.set_ylim(0.0, 16.2)
    top.set_yticks([0, 5, 10, 15])
    top.set_ylabel("Latency (ms)", labelpad=1)
    top.legend(
        handles=[
            Line2D([0], [0], color=C_NAIVE, lw=2.15, label="Naive invalidate"),
            Line2D([0], [0], color=C_SWR, lw=2.15, label="Prewarm + SWR"),
        ],
        loc="upper left",
        frameon=False,
        handlelength=1.7,
        handletextpad=0.4,
        labelspacing=0.22,
        borderaxespad=0.28,
        fontsize=10,
    )

    plot_swr_and_none(bottom, payload, publish, "hit_latency_ms", False, fill=True)
    for update_min in publish:
        bottom.axvline(update_min, color=C_UPDATE, lw=1.45, ls=(0, (2.5, 2)), zorder=3)
    bottom.set_ylim(0.0, 0.40)
    bottom.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    bottom.set_xticks([0, 1, 2, 3])
    bottom.set_xlabel("Time (hours)")
    bottom.set_ylabel("KV-append (ms)", labelpad=1)
    bottom.legend(
        handles=[
            Line2D([0], [0], color=C_SWR, lw=2.15, label="Prewarm + SWR"),
            Line2D(
                [0],
                [0],
                color=C_NONE,
                lw=2.4,
                ls=(0, (1.4, 1.15)),
                marker="o",
                ms=3.8,
                markerfacecolor="white",
                markeredgecolor=C_NONE,
                label="No dense update",
            ),
        ],
        loc="upper left",
        frameon=False,
        handlelength=1.7,
        handletextpad=0.4,
        labelspacing=0.18,
        borderaxespad=0.25,
        fontsize=10,
    )

    fig.subplots_adjust(left=0.155, right=0.965, top=0.93, bottom=0.11)
    fig.canvas.draw()
    bottom.get_xticklabels()[-1].set_ha("right")
    png = os.path.join(HERE, "figure.png")
    pdf = os.path.join(HERE, "figure.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
