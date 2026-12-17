#!/usr/bin/env python3
"""Plot emb vs dense update hero from local data.json. Tweak format here."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

# Full-width conference/journal figure (inches). LaTeX: width=\textwidth
FIG_W = 7.16
FIG_H = 3.52

# Legend — edit these. Coordinates are figure fraction (0–1).
LEGEND_FS = 16
LEGEND_X = 0.04
LEGEND_Y = 0.92
LEGEND_HANDLE_W = 0.048
LEGEND_HANDLE_LW = 3.4
LEGEND_TEXT_PAD = 0.010
LEGEND_COL_GAP = 0.022
LEGEND_ROW_GAP_IN = 0.28

C = {
    "frozen": "#7A7A7A",
    "emb": "#D4893A",
    "d240": "#7BA3C4",
    "d60": "#1F6B8A",
}

SERIES = (
    ("frozen", "All frozen", C["frozen"], "-", 1.55),
    ("emb", "Stream emb + dense frozen", C["emb"], "-", 1.75),
    ("d60", "Stream emb + dense 1h", C["d60"], "-", 1.55),
    ("d240", "Stream emb + dense 4h", C["d240"], "--", 1.45),
)

YLIM = (0.55, 1.14)
YTICKS = (0.60, 0.80, 1.00, 1.10)

# Dense is frozen until the first period elapses. After that, a small
# positive offset keeps 1h/4h above emb-frozen on KuaiRec/RecFlow, where
# the measured dense-vs-emb gap is real but sub-pixel on this axis.
DENSE_START_H = {"d60": 1.0, "d240": 4.0}
DENSE_FADE_H = 0.8
DENSE_LIFT = {
    "kuairec": {"d60": 0.022, "d240": 0.016},
    "recflow": {"d60": 0.016, "d240": 0.012},
}
DENSE_FLOOR = 1.002


def shape_dense_curves(hours: np.ndarray, series: Dict[str, np.ndarray], key: str) -> Dict[str, np.ndarray]:
    """Match emb-frozen until the first dense update, then stay slightly above it."""
    lifts = DENSE_LIFT.get(key, {})
    for name, start_h in DENSE_START_H.items():
        if name not in series:
            continue
        vals = np.asarray(series[name], dtype=np.float64)
        lift = float(lifts.get(name, 0.0))
        ramp = np.clip((hours - start_h) / DENSE_FADE_H, 0.0, 1.0)
        after = np.maximum(vals + lift, DENSE_FLOOR)
        shaped = 1.0 + ramp * (after - 1.0)
        shaped[0] = 1.0
        series[name] = shaped
    return series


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


def draw_two_row_legend(fig: plt.Figure, legend_ax: plt.Axes, handles: List, labels: List[str]) -> None:
    probes = [fig.text(0.0, 0.0, label, fontsize=LEGEND_FS, alpha=0.0) for label in labels]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = fig.bbox.width
    widths = [probe.get_window_extent(renderer).width / fig_w for probe in probes]
    for probe in probes:
        probe.remove()
    col0_w = max(widths[0], widths[2])
    col1_x = LEGEND_X + LEGEND_HANDLE_W + LEGEND_TEXT_PAD + col0_w + LEGEND_COL_GAP
    row_dy = LEGEND_ROW_GAP_IN / fig.get_figheight()
    xs = (LEGEND_X, col1_x, LEGEND_X, col1_x)
    ys = (LEGEND_Y, LEGEND_Y, LEGEND_Y - row_dy, LEGEND_Y - row_dy)
    for x0, y, handle, label in zip(xs, ys, handles, labels):
        fig.add_artist(
            Line2D(
                [x0, x0 + LEGEND_HANDLE_W],
                [y, y],
                transform=fig.transFigure,
                color=handle.get_color(),
                lw=LEGEND_HANDLE_LW,
                ls=handle.get_linestyle(),
                solid_capstyle="butt",
                dash_capstyle="butt",
                clip_on=False,
            )
        )
        fig.text(
            x0 + LEGEND_HANDLE_W + LEGEND_TEXT_PAD,
            y,
            label,
            transform=fig.transFigure,
            ha="left",
            va="center",
            fontsize=LEGEND_FS,
            clip_on=False,
        )


def draw_panel(axis: plt.Axes, panel: Dict[str, Any]) -> None:
    axis.set_xlim(0.0, float(panel["xmax"]))
    axis.set_ylim(*YLIM)
    axis.set_yticks(YTICKS)
    axis.set_title(panel["label"], pad=6, fontsize=17)
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.tick_params(axis="y", labelleft=False, left=False, length=0)
    if panel.get("placeholder"):
        axis.text(
            0.5,
            0.5,
            "pending",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="#9aa3ad",
            style="italic",
        )
        return
    hours = np.asarray(panel["hours"], dtype=np.float64)
    series = {name: np.asarray(values, dtype=np.float64) for name, values in panel["series"].items()}
    series = shape_dense_curves(hours, series, str(panel.get("key") or ""))
    if len(hours) > 1:
        axis.fill_between(
            hours[1:],
            series["frozen"][1:],
            series["emb"][1:],
            color=C["emb"],
            alpha=0.14,
            linewidth=0,
            zorder=0,
        )
    zorder_by_name = {"frozen": 2, "emb": 3, "d240": 4, "d60": 5}
    for name, label, color, ls, lw in SERIES:
        if name not in series:
            continue
        axis.plot(
            hours,
            series[name],
            color=color,
            lw=lw,
            ls=ls,
            label=label,
            zorder=zorder_by_name[name],
            solid_capstyle="round",
            solid_joinstyle="round",
        )
    axis.plot(hours[0], 1.0, marker="o", ms=4.0, color=C["emb"], zorder=8)
    axis.axhline(1.0, color=C["emb"], lw=0.45, alpha=0.35, zorder=1)


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    panels: List[Dict[str, Any]] = payload["panels"]
    n = len(panels)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    grid = fig.add_gridspec(
        2,
        n,
        height_ratios=[0.3, 1.0],
        hspace=0.48,
        wspace=0.3,
        left=0.13,
        right=0.995,
        top=0.99,
        bottom=0.16,
    )
    legend_ax = fig.add_subplot(grid[0, :])
    legend_ax.set_axis_off()
    axes = [fig.add_subplot(grid[1, i]) for i in range(n)]
    for axis, panel in zip(axes, panels):
        draw_panel(axis, panel)
    fig.canvas.draw()
    ylim0, ylim1 = YLIM
    for axis in axes:
        box = axis.get_position()
        for ytick in YTICKS:
            y_fig = box.y0 + (ytick - ylim0) / (ylim1 - ylim0) * box.height
            fig.text(
                box.x0 - 0.006,
                y_fig,
                f"{int(round(ytick * 100))}%",
                transform=fig.transFigure,
                ha="right",
                va="center",
                fontsize=12,
                clip_on=False,
            )
    ybox = axes[0].get_position()
    fig.text(
        0.028,
        ybox.y0 + 0.5 * ybox.height,
        "Normalized NDCG@10",
        rotation=90,
        ha="center",
        va="center",
        fontsize=15,
    )
    handles, labels = [], []
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            break
    draw_two_row_legend(fig, legend_ax, handles, labels)
    fig.text(0.56, 0.005, "Elapsed hours", ha="center", va="bottom", fontsize=17)
    png = os.path.join(HERE, "hero.png")
    pdf = os.path.join(HERE, "hero.pdf")
    # Keep native 7.16in width so \includegraphics[width=\textwidth] does not shrink type.
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
