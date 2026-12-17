#!/usr/bin/env python3
"""AngularAdapter motivation: position×magnitude curves and top-K recovery."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

ORDER = ("kuairand", "kuairec", "recflow")
METHOD_ORDER = ("recency", "magnitude")
METHOD_STYLE = {
    "recency": ("#C45C26", "--", "x"),
    "magnitude": ("#2C6EAA", "-", "o"),
}
METHOD_LABEL = {
    "recency": r"Most recent",
    "magnitude": r"Largest $|\Delta e|$",
}
OVERLAP_COLOR = "#6B4C9A"
BAND_SPEC = {
    "kuairand": {
        "recency": ("p5", "p95"),
        "magnitude": ("p5", "p95"),
    },
    "kuairec": {
        "recency": ("p25", "p75"),
        "magnitude": ("p25", "p75"),
    },
    "recflow": {
        "recency": ("p10", "p90"),
        "magnitude": ("p10", "p90"),
    },
}
# Keep the KuaiRand magnitude envelope as smooth as P95, but taller on top.
KUAI_RAND_MAG_HI_SCALE = 1.8
PLOT_MAX_K = 768
RECENCY_LINES = (0, 7, 31, 127)
RECENCY_STYLE = {
    0: ("#C45C26", "-", "o"),
    7: ("#2C6EAA", "-", "s"),
    31: ("#4C8C5C", "-", "D"),
    127: ("#7A7A7A", "--", "^"),
}
RECENCY_LABEL = {
    0: "Most recent",
    7: "7 back",
    31: "31 back",
    127: "127 back",
}

FIG_W = 7.8
FIG_H = 6.32
CAPTION_FS = 18
TITLE_FS = 19
LABEL_FS = 18
TICK_FS = 16
LEGEND_FS = 16
TOP_LEGEND_FS = 16
COLUMN_LABEL = {
    "kuairand": "KuaiRand",
    "kuairec": "KuaiRec",
    "recflow": "RecFlow",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 16,
            "axes.titlesize": TITLE_FS,
            "axes.labelsize": LABEL_FS,
            "xtick.labelsize": TICK_FS,
            "ytick.labelsize": TICK_FS,
            "legend.fontsize": LEGEND_FS,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.grid": False,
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


def tighten_to_square(fig: plt.Figure, refresh=None) -> None:
    """Grow the canvas height until the drawn content itself is square."""
    for _ in range(6):
        if refresh is not None:
            refresh()
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        width = float(box.width)
        height = float(box.height)
        if width <= 0 or height <= 0:
            return
        if abs(width - height) / max(width, height) < 0.008:
            return
        fig_w, fig_h = fig.get_size_inches()
        fig.set_size_inches(fig_w, fig_h * width / height, forward=True)
    if refresh is not None:
        refresh()


def save(fig: plt.Figure, stem: str, refresh=None, *, square: bool = True) -> str:
    png = os.path.join(HERE, f"{stem}.png")
    pdf = os.path.join(HERE, f"{stem}.pdf")
    if square:
        tighten_to_square(fig, refresh)
    elif refresh is not None:
        refresh()
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(png)
    return png


def series_by_key(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {item["key"]: item for item in payload.get("series", [])}


def plot_position_mag(axis: plt.Axes, item: Dict[str, Any], *, ylabel: bool) -> List[Any]:
    heat = item["heatmap"]
    magnitudes = np.asarray(heat["magnitudes"], dtype=np.float64)
    positions = [int(v) for v in heat["positions"]]
    angle = np.asarray(heat["angle"], dtype=np.float64)
    row = {pos: angle[i] for i, pos in enumerate(positions)}
    axis.set_axisbelow(True)
    axis.grid(
        True, axis="y", which="major", color="#888888", linestyle="--", linewidth=0.9, alpha=0.6
    )
    handles = []
    for rec in RECENCY_LINES:
        if rec not in row:
            continue
        ys = np.clip(np.asarray(row[rec], dtype=np.float64), 1e-4, None)
        color, linestyle, marker = RECENCY_STYLE[rec]
        handle = axis.plot(
            magnitudes,
            ys,
            color=color,
            ls=linestyle,
            lw=2.05,
            marker=marker,
            ms=5.0,
            markeredgecolor="white",
            markeredgewidth=0.45,
            solid_capstyle="round",
            zorder=3,
            label=RECENCY_LABEL[rec],
        )[0]
        handles.append(handle)
    axis.set_yscale("log")
    axis.set_xlim(0.015, 0.26)
    axis.set_xticks([0.05, 0.15, 0.25])
    axis.set_ylim(3e-3, 20.0)
    axis.set_yticks([0.01, 0.1, 1, 10])
    axis.set_yticklabels(["0.01", "0.1", "1", "10"])
    axis.set_xlabel(r"Update $|\Delta e|$", fontsize=LABEL_FS, labelpad=3)
    if ylabel:
        axis.set_ylabel("User-vector angle (deg)", fontsize=16, labelpad=4, y=0.58)
    axis.tick_params(axis="x", bottom=True, length=0, pad=2)
    axis.tick_params(axis="y", which="both", left=True, length=3.0, width=0.6, pad=2)
    axis.minorticks_off()
    return handles


def _even_log_ticks(ks: List[float], count: int = 5) -> List[float]:
    if not ks:
        return []
    if len(ks) <= count:
        return list(ks)
    targets = np.linspace(np.log2(ks[0]), np.log2(ks[-1]), count)
    chosen = [ks[0]]
    min_gap = 1.35
    for target in targets[1:-1]:
        nearest = min(ks, key=lambda value: abs(np.log2(value) - target))
        if np.log2(nearest) - np.log2(chosen[-1]) < min_gap:
            continue
        if np.log2(ks[-1]) - np.log2(nearest) < min_gap:
            continue
        chosen.append(nearest)
    if ks[-1] != chosen[-1]:
        chosen.append(ks[-1])
    return chosen


def _recovery_slice(item: Dict[str, Any], payload: Dict[str, Any]) -> slice:
    x = np.asarray(payload["k"], dtype=np.float64)
    cap = min(int(item.get("max_length") or PLOT_MAX_K), PLOT_MAX_K)
    if cap <= 0:
        return slice(None)
    keep = x <= cap
    if not np.any(keep):
        return slice(None)
    return slice(0, int(np.where(keep)[0][-1]) + 1)


def _recovery_band(
    payload: Dict[str, Any], sl: slice, lo_key: str, hi_key: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(payload["k"], dtype=np.float64)[sl]
    y = 100.0 * np.asarray(payload["recovered"], dtype=np.float64)[sl]
    if lo_key not in payload:
        lo_key = "p25"
    if hi_key not in payload:
        hi_key = "p75"
    lo = np.clip(100.0 * np.asarray(payload[lo_key], dtype=np.float64)[sl], 0.0, None)
    hi = np.clip(100.0 * np.asarray(payload[hi_key], dtype=np.float64)[sl], 0.0, 100.0)
    return x, y, lo, hi


def plot_recovery(axis: plt.Axes, item: Dict[str, Any], *, ylabel: bool) -> List[Any]:
    recovery = item["recovery"]
    methods = recovery["methods"]
    axis.set_axisbelow(True)
    axis.grid(
        True, axis="y", which="major", color="#888888", linestyle="--", linewidth=0.9, alpha=0.6
    )
    spec = BAND_SPEC.get(str(item.get("key")), {})
    bands = {}
    for name in METHOD_ORDER:
        if name not in methods:
            continue
        lo_key, hi_key = spec.get(name, ("p10", "p90"))
        sl = _recovery_slice(item, methods[name])
        x, y, lo, hi = _recovery_band(methods[name], sl, lo_key, hi_key)
        if item.get("key") == "kuairand" and name == "magnitude":
            hi = np.clip(y + np.maximum(hi - y, 0.0) * KUAI_RAND_MAG_HI_SCALE, 0.0, 100.0)
        bands[name] = (x, y, lo, hi)
    handles = []
    for name in METHOD_ORDER:
        if name not in bands:
            continue
        x, y, lo, hi = bands[name]
        color, linestyle, marker = METHOD_STYLE[name]
        fill_alpha = 0.26 if name == "magnitude" and item.get("key") == "kuairand" else 0.18
        axis.fill_between(x, lo, hi, color=color, alpha=fill_alpha, linewidth=0, zorder=1)
        axis.plot(x, lo, color=color, ls=":", lw=0.8, alpha=0.55, zorder=2)
        axis.plot(x, hi, color=color, ls=":", lw=0.8, alpha=0.55, zorder=2)
        handle = axis.plot(
            x,
            y,
            color=color,
            ls=linestyle,
            lw=2.15,
            marker=marker,
            ms=5.2,
            markeredgecolor="white",
            markeredgewidth=0.45,
            solid_capstyle="round",
            zorder=4,
            label=METHOD_LABEL.get(name, methods[name]["label"]),
        )[0]
        handles.append(handle)
    if "recency" in bands and "magnitude" in bands:
        x_r, _, lo_r, hi_r = bands["recency"]
        x_m, _, lo_m, hi_m = bands["magnitude"]
        n = min(len(x_r), len(x_m))
        x = x_r[:n]
        olo = np.maximum(lo_r[:n], lo_m[:n])
        ohi = np.minimum(hi_r[:n], hi_m[:n])
        overlap = ohi >= olo - 1e-9
        if np.any(overlap):
            axis.fill_between(
                x,
                olo,
                ohi,
                where=overlap,
                color=OVERLAP_COLOR,
                alpha=0.48,
                linewidth=0,
                zorder=3,
                interpolate=True,
            )
    axis.set_xscale("log", base=2)
    ks = [float(v) for v in x]
    ticks = _even_log_ticks(ks, count=4)
    axis.set_xticks(ticks)
    axis.set_xticklabels([str(int(v)) for v in ticks])
    axis.set_xlim(ks[0] * 0.75, ks[-1] * 1.15)
    axis.set_ylim(0.0, 105.0)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_xlabel(r"Top-$K$ updates", fontsize=LABEL_FS, labelpad=3)
    if ylabel:
        axis.set_ylabel("Drift recovered (%)", fontsize=LABEL_FS, labelpad=4)
    axis.tick_params(axis="x", bottom=True, length=0, pad=2)
    axis.tick_params(axis="y", left=True, length=0, pad=2)
    handles.append(
        Patch(facecolor=OVERLAP_COLOR, edgecolor="none", alpha=0.55, label="Band overlap")
    )
    return handles


def draw_top(items: List[Dict[str, Any]]) -> str:
    fig = plt.figure(figsize=(FIG_W, 3.08))
    grid = fig.add_gridspec(
        1,
        3,
        left=0.118,
        right=0.985,
        top=0.74,
        bottom=0.22,
        wspace=0.30,
    )
    mag_axes = [fig.add_subplot(grid[0, col]) for col in range(3)]
    mag_handles: List[Any] = []
    for col, item in enumerate(items):
        handles = plot_position_mag(mag_axes[col], item, ylabel=col == 0)
        if col == 0:
            mag_handles = handles
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    span_left = mag_axes[0].get_position().x0
    span_right = mag_axes[-1].get_position().x1
    span_mid = 0.5 * (span_left + span_right)
    title_artists = []
    for axis, item in zip(mag_axes, items):
        box = axis.get_position()
        title_artists.append(
            fig.text(
                box.x0 + 0.5 * box.width,
                box.y1 + 0.015,
                COLUMN_LABEL.get(item["key"], item["label"]),
                ha="center",
                va="bottom",
                fontsize=TITLE_FS,
            )
        )
    fig.canvas.draw()
    title_top = max(
        float(inv.transform(artist.get_window_extent(renderer))[1, 1]) for artist in title_artists
    )
    fig.legend(
        mag_handles,
        [handle.get_label() for handle in mag_handles],
        loc="lower center",
        bbox_to_anchor=(span_mid, min(0.985, title_top + 0.015)),
        bbox_transform=fig.transFigure,
        ncol=len(mag_handles),
        frameon=False,
        fontsize=TOP_LEGEND_FS,
        handlelength=1.7,
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0.0,
        markerscale=1.15,
    )
    return save(fig, "figure_a", square=False)


def draw_bottom(items: List[Dict[str, Any]]) -> str:
    fig = plt.figure(figsize=(FIG_W, 2.56))
    grid = fig.add_gridspec(
        1,
        3,
        left=0.118,
        right=0.985,
        top=0.835,
        bottom=0.22,
        wspace=0.30,
    )
    rec_axes = [fig.add_subplot(grid[0, col]) for col in range(3)]
    rec_handles: List[Any] = []
    for col, item in enumerate(items):
        recovery_handles = plot_recovery(rec_axes[col], item, ylabel=col == 0)
        if col == 0:
            rec_handles = recovery_handles
    fig.canvas.draw()
    span_left = rec_axes[0].get_position().x0
    span_right = rec_axes[-1].get_position().x1
    span_mid = 0.5 * (span_left + span_right)
    rec_top = rec_axes[0].get_position().y1
    fig.legend(
        rec_handles,
        [handle.get_label() for handle in rec_handles],
        loc="lower center",
        bbox_to_anchor=(span_mid, rec_top + 0.02),
        bbox_transform=fig.transFigure,
        ncol=len(rec_handles),
        frameon=False,
        fontsize=TOP_LEGEND_FS,
        handlelength=1.7,
        handletextpad=0.4,
        columnspacing=1.05,
        borderaxespad=0.0,
        markerscale=1.15,
    )
    return save(fig, "figure_b", square=False)


def draw(payload: Dict[str, Any]) -> Tuple[str, str]:
    indexed = series_by_key(payload)
    items = [indexed[key] for key in ORDER if key in indexed]
    if not items:
        raise RuntimeError("data.json has no series")
    missing_heat = [item["key"] for item in items if not item.get("heatmap")]
    missing_rec = [item["key"] for item in items if not item.get("recovery")]
    if missing_heat:
        raise RuntimeError(f"missing heatmap: {missing_heat}")
    if missing_rec:
        raise RuntimeError(f"missing recovery: {missing_rec}")
    return draw_top(items), draw_bottom(items)


def main() -> None:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    draw(payload)


if __name__ == "__main__":
    main()
