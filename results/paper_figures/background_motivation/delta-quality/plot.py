#!/usr/bin/env python3
"""Plot Δ→angle and angle→fidelity as two paper figures from local data.json."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

# Two emb-kv-cost panels on one row; shared legend sits across both.
FIG_W = 8
FIG_H = 3.72
DELTA_XMAX = 0.08
RIDGE_EDGES = (0.00, 0.02, 0.04, 0.06, 0.08)
RIDGE_ANGLE_MAX = 16.0
RIDGE_MIN_N = 25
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


def measured_delta(item: Dict[str, Any], xmax: float) -> tuple[np.ndarray, ...]:
    """Keep origin plus measured bins through the first sample just above xmax."""
    x = np.asarray(item["delta"]["delta"], dtype=np.float64)
    y = np.asarray(item["delta"]["angle"], dtype=np.float64)
    lo = np.asarray(item["delta"]["p25"], dtype=np.float64)
    hi = np.asarray(item["delta"]["p75"], dtype=np.float64)
    order = np.argsort(x)
    x, y, lo, hi = x[order], y[order], lo[order], hi[order]
    keep = x <= xmax + 0.004
    return x[keep], y[keep], lo[keep], hi[keep]


def plot_delta_scatter(axis: plt.Axes, series: List[Dict[str, Any]]) -> list:
    """Mean angle vs Δ with p25–p75 bars; no polyline, so the trend is the points."""
    handles = []
    ymax = 0.0
    for item in series:
        color, marker = STYLE[item["key"]]
        x, y, lo, hi = measured_delta(item, DELTA_XMAX)
        yerr = np.vstack([np.maximum(0.0, y - lo), np.maximum(0.0, hi - y)])
        axis.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=1.2,
            capsize=2.3,
            capthick=1.05,
            alpha=0.78,
            zorder=2,
        )
        handle = axis.plot(
            x,
            y,
            linestyle="none",
            marker=marker,
            ms=7.2,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            zorder=4,
            label=item["label"],
        )[0]
        handles.append(handle)
        ymax = max(ymax, float(hi.max()), float(y.max()))
    axis.set_xlim(-0.004, DELTA_XMAX + 0.008)
    axis.set_xticks(np.arange(0.0, DELTA_XMAX + 1e-12, 0.02))
    axis.set_ylim(0.0, max(15.0, ymax * 1.08))
    axis.set_xlabel(r"Item embedding change $\Delta$", fontsize=XLABEL_FS)
    axis.set_ylabel("User-vector angle (deg)", fontsize=YLABEL_ANGLE_FS, labelpad=4)
    return handles


def finish_pair(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    handles: list,
    series: List[Dict[str, Any]],
) -> None:
    fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.24, wspace=0.44)
    order = ["kuairand", "kuairec", "recflow"]
    indexed = {item["key"]: (handle, item["label"]) for handle, item in zip(handles, series)}
    fig.legend(
        [indexed[key][0] for key in order],
        [indexed[key][1] for key in order],
        loc="lower center",
        bbox_to_anchor=(0.545, 0.88),
        ncol=len(series),
        frameon=False,
        handlelength=1.2,
        handletextpad=0.55,
        columnspacing=2.3,
        borderaxespad=0.0,
        fontsize=LEGEND_FS,
        markerscale=1.35,
    )
    captions = (
        r"(a) Embedding $\Delta$ rotates the user vector",
        "(b) Larger angle lowers NDCG@10",
    )
    offsets = (0.0, -0.04)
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


def draw_scatter(series: List[Dict[str, Any]]) -> str:
    """Keep the line-chart figure; this is a scatter/error-bar alternative for (a)."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    handles = plot_delta_scatter(axes[0], series)
    plot_series(axes[1], series, fidelity=True)
    finish_pair(fig, axes, handles, series)
    return save(fig, "figure_scatter")


def silverman_bw(values: np.ndarray) -> float:
    n = max(int(values.size), 1)
    std = float(np.std(values))
    q75, q25 = np.percentile(values, [75.0, 25.0])
    iqr = float(q75 - q25)
    sigma = min(std, iqr / 1.34) if iqr > 1e-8 else std
    sigma = max(sigma, 0.12)
    return 1.20 * 1.06 * sigma * n ** (-0.2)


def kde_1d(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size > 8000:
        values = np.random.default_rng(0).choice(values, 8000, replace=False)
    n = int(values.size)
    bw = silverman_bw(values)
    dens = np.zeros_like(grid)
    for start in range(0, n, 2000):
        sl = values[start : start + 2000]
        z = (grid[:, None] - sl[None, :]) / bw
        dens += np.exp(-0.5 * z * z).sum(axis=1)
    dens /= n * bw * np.sqrt(2.0 * np.pi)
    return dens


def load_ridge_samples() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    path = os.path.join(HERE, "ridge_samples.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}; run build_ridge_data.py first")
    packed = np.load(path)
    out = {}
    for key in STYLE:
        out[key] = (
            np.asarray(packed[f"{key}_delta"], dtype=np.float64),
            np.asarray(packed[f"{key}_angle"], dtype=np.float64),
        )
    return out


def bin_angles(delta: np.ndarray, angle: np.ndarray) -> List[np.ndarray]:
    edges = np.asarray(RIDGE_EDGES, dtype=np.float64)
    bins: List[np.ndarray] = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if i == len(edges) - 2:
            mask = (delta >= left) & (delta <= right)
        else:
            mask = (delta >= left) & (delta < right)
        vals = angle[mask]
        vals = vals[np.isfinite(vals) & (vals >= 0.0) & (vals <= 30.0)]
        bins.append(vals)
    return bins


def plot_ridge_rows(
    axes: Sequence[plt.Axes],
    series: List[Dict[str, Any]],
    samples: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> list:
    order = ["kuairand", "kuairec", "recflow"]
    indexed = {item["key"]: item for item in series}
    grid = np.linspace(0.0, RIDGE_ANGLE_MAX, 256)
    spacing = 1.0
    peak = 1.15
    handle_map: Dict[str, Line2D] = {}
    for axis, key in zip(axes, order):
        item = indexed[key]
        color, marker = STYLE[key]
        bins = bin_angles(*samples[key])
        curves: List[np.ndarray | None] = []
        medians: List[float] = []
        for vals in bins:
            if vals.size < RIDGE_MIN_N:
                curves.append(None)
                medians.append(float("nan"))
                continue
            dens = kde_1d(vals, grid)
            curves.append(dens)
            medians.append(float(np.median(vals)))
        scale = max((float(dens.max()) for dens in curves if dens is not None), default=0.0)
        n_bins = len(RIDGE_EDGES) - 1
        for i, dens in enumerate(curves):
            y0 = float(i * spacing)
            axis.hlines(
                y0,
                0.0,
                RIDGE_ANGLE_MAX,
                color="#d7dee6",
                lw=0.7,
                zorder=1,
            )
            if dens is None or scale <= 1e-12:
                continue
            local = float(dens.max()) / scale * peak
            height = dens / scale * peak
            if local < 0.62 * peak:
                height = height * (0.62 * peak / local)
            axis.fill_between(
                grid,
                y0,
                y0 + height,
                color=color,
                alpha=0.34,
                linewidth=0,
                zorder=2 + i,
                clip_on=True,
            )
            axis.plot(
                grid,
                y0 + height,
                color=color,
                lw=1.35,
                zorder=3 + i,
                solid_capstyle="round",
                clip_on=True,
            )
            med = medians[i]
            if np.isfinite(med):
                axis.plot(
                    med,
                    y0 + float(np.interp(med, grid, height)),
                    linestyle="none",
                    marker=marker,
                    color=color,
                    ms=5.2,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    zorder=8,
                    clip_on=False,
                )
        handle_map[key] = Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            linestyle="none",
            ms=7.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=item["label"],
        )
        axis.set_xlim(0.0, RIDGE_ANGLE_MAX)
        axis.set_ylim(-0.16, (n_bins - 1) * spacing + peak + 0.10)
        axis.set_yticks([i * spacing for i in range(len(RIDGE_EDGES) - 1)])
        axis.set_yticklabels([f"{edge:.2f}" for edge in RIDGE_EDGES[1:]])
        axis.grid(False)
        axis.tick_params(axis="both", labelsize=11)
    for axis in axes[:-1]:
        axis.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("User-vector angle (deg)", fontsize=XLABEL_FS, labelpad=2)
    axes[1].set_ylabel(r"Item embedding change $\Delta$", fontsize=14, labelpad=3)
    return [handle_map[item["key"]] for item in series]


def draw_ridge(series: List[Dict[str, Any]]) -> str:
    samples = load_ridge_samples()
    fig = plt.figure(figsize=(FIG_W, 4.55))
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.0, 1.02],
        height_ratios=[1.0, 1.0, 1.0],
        left=0.12,
        right=0.985,
        top=0.86,
        bottom=0.24,
        wspace=0.34,
        hspace=0.16,
    )
    row_axes = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    fidelity = fig.add_subplot(grid[:, 1])
    handles = plot_ridge_rows(row_axes, series, samples)
    plot_series(fidelity, series, fidelity=True)
    fidelity.xaxis.labelpad = 2
    order = ["kuairand", "kuairec", "recflow"]
    indexed = {item["key"]: (handle, item["label"]) for handle, item in zip(handles, series)}
    fig.legend(
        [indexed[key][0] for key in order],
        [indexed[key][1] for key in order],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.875),
        ncol=len(series),
        frameon=False,
        handlelength=1.2,
        handletextpad=0.55,
        columnspacing=2.3,
        borderaxespad=0.0,
        fontsize=LEGEND_FS,
        markerscale=1.35,
    )
    left_box = row_axes[-1].get_position()
    right_box = fidelity.get_position()
    fig.text(
        left_box.x0 + 0.5 * left_box.width,
        0.02,
        r"(a) Embedding $\Delta$ rotates the user vector",
        ha="center",
        va="bottom",
        fontsize=12,
    )
    fig.text(
        right_box.x0 + 0.5 * right_box.width,
        0.02,
        "(b) Larger angle lowers NDCG@10",
        ha="center",
        va="bottom",
        fontsize=12,
    )
    return save(fig, "figure_ridge")


def main() -> None:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    series = payload["series"]
    draw(series)
    draw_ridge(series)


if __name__ == "__main__":
    main()
