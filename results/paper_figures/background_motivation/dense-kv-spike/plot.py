#!/usr/bin/env python3
"""Plot trace-driven latency recovery after hourly dense updates."""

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
FIG_H = 2.85

C_DENSE = "#B33B3B"
C_REUSE = "#2C6EAA"
C_UPDATE = "#6E6E6E"
C_GRID = "#dde3ea"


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


def causal_smooth(
    values: np.ndarray,
    time_h: np.ndarray,
    publish_h: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Smooth within each cache epoch without leaking across dense updates."""
    smoothed = values.copy()
    reset_indices = {
        int(np.searchsorted(time_h, update_h)) for update_h in publish_h
    }
    for index in range(1, len(values)):
        if index in reset_indices:
            smoothed[index] = values[index]
        else:
            smoothed[index] = alpha * values[index] + (1.0 - alpha) * smoothed[index - 1]
    return smoothed


def recflow_panel(payload: dict) -> dict:
    panels = payload.get("panels") or []
    for panel in panels:
        if panel.get("key") == "recflow":
            return panel
    if panels:
        return panels[0]
    return {
        "timeline": payload["timeline"],
        "timeline_no_update": payload["timeline_no_update"],
    }


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)

    panel = recflow_panel(payload)
    timeline = panel["timeline"]
    reuse = panel["timeline_no_update"]
    time_h = np.asarray(timeline["time_min"], dtype=np.float64) / 60.0
    latency = np.asarray(timeline["mean_latency_ms"], dtype=np.float64)
    ci_low = np.asarray(timeline["latency_ci_low_ms"], dtype=np.float64)
    ci_high = np.asarray(timeline["latency_ci_high_ms"], dtype=np.float64)
    reuse_lat = np.asarray(reuse["mean_latency_ms"], dtype=np.float64)
    reuse_low = np.asarray(reuse["latency_ci_low_ms"], dtype=np.float64)
    reuse_high = np.asarray(reuse["latency_ci_high_ms"], dtype=np.float64)
    publish_h = np.asarray(timeline["publish_times_min"], dtype=np.float64) / 60.0
    trend = causal_smooth(latency, time_h, publish_h)
    reuse_trend = causal_smooth(reuse_lat, time_h, np.asarray([]))

    fig, axis = plt.subplots(figsize=(FIG_W, FIG_H))
    axis.fill_between(
        time_h, reuse_low, reuse_high, color=C_REUSE, alpha=0.10, linewidth=0, zorder=2
    )
    axis.plot(
        time_h,
        reuse_trend,
        color=C_REUSE,
        lw=2.1,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4,
    )
    axis.fill_between(
        time_h, ci_low, ci_high, color=C_DENSE, alpha=0.12, linewidth=0, zorder=3
    )
    axis.plot(
        time_h,
        trend,
        color=C_DENSE,
        lw=2.1,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )

    ymax = 16.2
    for update_h in publish_h:
        axis.axvline(update_h, color=C_UPDATE, lw=1.45, ls=(0, (2.5, 2)), zorder=3)
        axis.text(
            update_h,
            1.012,
            "Update",
            transform=axis.get_xaxis_transform(),
            fontsize=12,
            color=C_UPDATE,
            ha="center",
            va="bottom",
            clip_on=False,
            zorder=6,
        )

    xmax = float(payload["window_min"]) / 60.0
    axis.set_xlim(0.0, xmax)
    axis.set_ylim(0.0, ymax)
    axis.set_xticks([0, 0.5, 1.5, 2.5, 3])
    axis.set_yticks([0, 5, 10, 15])
    axis.set_xlabel("Time (hours)")
    axis.set_ylabel("Latency (ms)", labelpad=1)

    peak_i = min(int(np.searchsorted(time_h, publish_h[-1])), len(time_h) - 1)
    peak_xy = (float(time_h[peak_i]), float(trend[peak_i]))
    axis.plot(
        peak_xy[0],
        peak_xy[1],
        marker="o",
        ms=13.5,
        mfc="none",
        mec="black",
        mew=1.55,
        zorder=8,
    )
    axis.annotate(
        "All KV invalid",
        xy=peak_xy,
        xytext=(1.62, 11.15),
        fontsize=11,
        fontweight="bold",
        color="black",
        ha="left",
        va="center",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "lw": 1.5,
            "shrinkA": 2,
            "shrinkB": 7,
            "connectionstyle": "arc3,rad=0.08",
        },
        zorder=7,
    )

    handles = [
        Line2D([0], [0], color=C_DENSE, lw=2.1, label="Dense update"),
        Line2D([0], [0], color=C_REUSE, lw=2.1, label="No dense update"),
    ]
    axis.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        handlelength=1.55,
        handletextpad=0.4,
        labelspacing=0.28,
        borderaxespad=0.35,
        fontsize=11,
    )
    fig.subplots_adjust(left=0.155, right=0.965, top=0.90, bottom=0.155)
    axis.get_xticklabels()[-1].set_ha("right")
    png = os.path.join(HERE, "figure.png")
    pdf = os.path.join(HERE, "figure.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
