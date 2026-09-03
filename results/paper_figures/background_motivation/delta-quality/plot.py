#!/usr/bin/env python3
"""Plot Δ→angle and angle→fidelity as two paper figures from local data.json."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

# Two emb-kv-cost panels on one row; shared legend sits across both.
FIG_W = 8
FIG_H = 3.72
LEGEND_FS = 16
XLABEL_FS = 16
YLABEL_ANGLE_FS = 16
YLABEL_RANK_FS = 16
CAPTION_FS = 14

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
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.linewidth": 1.05,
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


def common_xmax(values: Sequence[np.ndarray]) -> float:
    return float(min(np.max(x) for x in values))


def clip_to_xmax(x: np.ndarray, xmax: float, *curves: np.ndarray) -> tuple[np.ndarray, ...]:
    """Keep x <= xmax and append a linearly interpolated endpoint at xmax."""
    x = np.asarray(x, dtype=np.float64)
    curves = tuple(np.asarray(c, dtype=np.float64) for c in curves)
    if x.size == 0:
        return (x, *curves)
    keep = x <= xmax + 1e-12
    if bool(np.all(keep)):
        return (x, *curves)
    beyond = np.flatnonzero(~keep)
    x_kept = x[keep]
    kept = [c[keep] for c in curves]
    if x_kept.size == 0:
        return (x[:1], *(c[:1] for c in curves))
    x_lo = float(x_kept[-1])
    x_hi = float(x[beyond[0]])
    t = 0.0 if x_hi <= x_lo else (xmax - x_lo) / (x_hi - x_lo)
    x_out = np.append(x_kept, xmax)
    outs = []
    for curve, left in zip(curves, kept):
        y_lo = float(left[-1])
        y_hi = float(curve[beyond[0]])
        outs.append(np.append(left, y_lo + t * (y_hi - y_lo)))
    return (x_out, *outs)


def plot_series(
    axis: plt.Axes,
    series: List[Dict[str, Any]],
    *,
    fidelity: bool,
) -> list:
    handles = []
    if fidelity:
        xmax = common_xmax(
            [np.asarray(item["fidelity"]["angle"], dtype=np.float64) for item in series]
        )
    else:
        xmax = common_xmax(
            [np.asarray(item["delta"]["delta"], dtype=np.float64) for item in series]
        )
    ymax = 0.0
    ymin = 1.0
    for item in series:
        color, marker = STYLE[item["key"]]
        if fidelity:
            fid = item["fidelity"]
            x, y = clip_to_xmax(
                np.asarray(fid["angle"], dtype=np.float64),
                xmax,
                np.asarray(fid.get("ndcg10", fid["ndcg50"]), dtype=np.float64),
            )
            markevery = max(1, len(x) // 8)
        else:
            delta = item["delta"]
            x, y, lo, hi = clip_to_xmax(
                np.asarray(delta["delta"], dtype=np.float64),
                xmax,
                np.asarray(delta["angle"], dtype=np.float64),
                np.asarray(delta["p25"], dtype=np.float64),
                np.asarray(delta["p75"], dtype=np.float64),
            )
            axis.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0, zorder=1)
            markevery = 1
            ymax = max(ymax, float(hi.max()), float(y.max()))
        line = axis.plot(
            x,
            y,
            color=color,
            lw=2.1,
            marker=marker,
            ms=5.2,
            markevery=markevery,
            markeredgecolor="white",
            markeredgewidth=0.5,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            label=item["label"],
        )[0]
        handles.append(line)
        ymin = min(ymin, float(y.min()))
    if fidelity:
        axis.set_xlim(0.0, xmax * 1.04)
        lo = max(0.0, float(np.floor((ymin - 0.025) * 20.0) / 20.0))
        axis.set_ylim(lo, 1.008)
        axis.set_yticks(np.arange(lo, 1.001, 0.05))
        axis.set_xlabel("User-vector angle (deg)",fontsize=XLABEL_FS)
        axis.set_ylabel("Ranking fidelity\n(NDCG@10)", fontsize=YLABEL_RANK_FS, labelpad=6)
    else:
        axis.set_xlim(0.0, xmax * 1.08)
        axis.set_ylim(0.0, ymax * 1.10)
        axis.set_xlabel(r"Item embedding change $\Delta$",fontsize=XLABEL_FS)
        axis.set_ylabel("User-vector angle (deg)", fontsize=YLABEL_ANGLE_FS, labelpad=4)
    return handles


def draw(series: List[Dict[str, Any]]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    handles = plot_series(axes[0], series, fidelity=False)
    plot_series(axes[1], series, fidelity=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.24, wspace=0.44)
    order = ["kuairand", "kuairec", "recflow"]
    indexed = {item["key"]: (handle, item["label"]) for handle, item in zip(handles, series)}
    legend_handles = [indexed[key][0] for key in order]
    legend_labels = [indexed[key][1] for key in order]
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.545, 0.88),
        ncol=len(series),
        frameon=False,
        handlelength=1.6,
        handletextpad=0.8,
        columnspacing=2.3,
        borderaxespad=0.0,
        fontsize=LEGEND_FS,
        markerscale=1.25,
    )
    captions = (
        r"(a) Embedding $\Delta$ rotates the user vector",
        "(b) Larger angle lowers NDCG@10",
    )
    offsets = (0.0, -0.04)  # (a) 不动，(b) 往左
    for axis, caption, dx in zip(axes, captions, offsets):
        box = axis.get_position()
        fig.text(
            box.x0 + 0.5 * box.width + dx,
            0.025,
            caption,
            ha="center",
            va="bottom",
            fontsize=CAPTION_FS,
        )
    path = save(fig, "figure")
    for stem in ("delta", "fidelity"):
        for ext in (".png", ".pdf"):
            src = os.path.join(HERE, f"figure{ext}")
            dst = os.path.join(HERE, f"{stem}{ext}")
            if os.path.isfile(src):
                with open(src, "rb") as handle:
                    payload = handle.read()
                with open(dst, "wb") as handle:
                    handle.write(payload)
    return path


def main() -> None:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    draw(payload["series"])


if __name__ == "__main__":
    main()
