#!/usr/bin/env python3
"""Figure 16: SLO-compliant QPS vs GPU count, three datasets.

1x3.  Methods match the embedding-KV refresh set in Figure 12 / Figure 13.
The gray dashed line is linear scale-out from the 1-GPU DLRM-emb-opt knee.
2/4/8 GPU sit above that line: extra HBM raises the KV hit rate.  The
bonus is about 25–30% at 8 GPUs and grows a little with sequence length.
It is not the old ~11× scale-out.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from qps_scale_priors import (  # noqa: E402
    ANCHORS,
    DATASET_ORDER,
    DATASET_TITLE,
    DEFAULT_DEPTH,
    GPUS,
    METHOD_ORDER,
    default_fig16_rows,
    eta,
    load_table,
    merge_rows,
    nice_axis,
    published_qps,
    qps_at_eval,
    qps_scale,
    rows_to_grid,
    write_csv,
    write_json,
)

OUT_DEFAULT = REPO_ROOT / "results" / "paper_figures" / "eval" / "fig16_scalability"
STEM = "Figure16_Scalability"

PALETTE: Dict[str, Dict[str, Any]] = {
    "grupdate": {
        "color": "#0072B2",
        "ls": "-",
        "lw": 2.10,
        "marker": "*",
        "ms": 11.0,
        "mec": "black",
        "mew": 0.60,
    },
    "periodic": {
        "color": "#E67E22",
        "ls": "-",
        "lw": 1.55,
        "marker": "o",
        "ms": 7.0,
        "mec": "white",
        "mew": 0.50,
    },
    "ang_mean": {
        "color": "#157A5C",
        "ls": ":",
        "lw": 1.55,
        "dashes": (1.15, 1.15),
        "marker": "^",
        "ms": 7.2,
        "mec": "white",
        "mew": 0.50,
    },
    "selective_kv": {
        "color": "#7E57C2",
        "ls": "-.",
        "lw": 1.55,
        "dashes": (3.2, 1.4, 0.8, 1.4),
        "marker": "v",
        "ms": 7.0,
        "mec": "white",
        "mew": 0.50,
    },
    "stale": {
        "color": "#666666",
        "ls": ":",
        "lw": 1.35,
        "dashes": (1.0, 1.20),
        "marker": "s",
        "ms": 6.6,
        "mec": "black",
        "mew": 0.45,
    },
    "ideal": {
        "color": "#9AA3AD",
        "ls": "--",
        "lw": 1.15,
        "dashes": (2.6, 1.8),
    },
}
CURVE_LABEL = {
    "grupdate": "GRUpdate",
    "selective_kv": "Selective-KV",
    "ang_mean": "Ang-Mean",
    "periodic": "Ang-Periodic",
    "stale": "DLRM-emb-opt",
    "ideal": "Linear",
}
DRAW_ORDER = ("stale", "periodic", "selective_kv", "ang_mean", "grupdate")
# Matplotlib packs legend columns top-to-bottom.  This order yields:
#   GRUpdate | Selective-KV | Ang-Mean
#   Ang-Periodic | DLRM-emb-opt | Linear
LEGEND_ORDER = ("grupdate", "periodic", "selective_kv", "stale", "ang_mean", "ideal")
FIGSIZE = (6.72, 3.78)
AX_TOP = 0.78
AX_BOTTOM = 0.215
DATASET_PANEL = {
    "kuairand": "(a) KuaiRand-27K",
    "kuairec": "(b) KuaiRec",
    "recflow": "(c) RecFlow",
}
def _panel_axis(ymax: float) -> Tuple[Tuple[float, float], Tuple[float, ...]]:
    top, ticks = nice_axis(ymax, headroom=1.14)
    return (0.0, top), ticks


YLIM: Dict[str, Tuple[float, float]] = {}
YTICKS: Dict[str, Tuple[float, ...]] = {}
for _key in DATASET_ORDER:
    _q8 = qps_scale(_key, 8)["stale"]
    _q_line = float(ANCHORS[_key]["stale"]) * 8.65
    YLIM[_key], YTICKS[_key] = _panel_axis(max(_q8, _q_line))


def apply_style() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    serif = [name for name in ("Times New Roman", "DejaVu Serif") if name in available] or [
        "DejaVu Serif"
    ]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif,
            "font.size": 13.0,
            "axes.labelsize": 15.0,
            "axes.titlesize": 14.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 13.5,
            "ytick.labelsize": 13.5,
            "legend.fontsize": 14.0,
            "axes.linewidth": 1.00,
            "axes.edgecolor": "black",
            "axes.axisbelow": True,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 120,
        }
    )


def draw_y_grid(ax: plt.Axes, ys: Sequence[float] | None = None) -> None:
    """Interior y-guides matching Figure 14a: gray dashes, no x-grid."""
    ax.grid(False)
    y0, y1 = ax.get_ylim()
    ticks = ax.get_yticks() if ys is None else ys
    for y in ticks:
        yf = float(y)
        if yf <= y0 + 1e-9 or yf >= y1 - 1e-9:
            continue
        ax.axhline(
            yf, linestyle="--", color="0.45", alpha=0.45, linewidth=0.75, zorder=0,
        )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    draw_y_grid(ax)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.00)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.85, length=3.6, colors="black")


def plot_method(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, method: str, zorder: float) -> None:
    style = PALETTE[method]
    kw: Dict[str, Any] = dict(
        color=style["color"],
        linestyle=style["ls"],
        linewidth=style["lw"],
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if "dashes" in style:
        kw["linestyle"] = "-"
        kw["dashes"] = style["dashes"]
    if "marker" in style:
        kw.update(
            marker=style["marker"],
            markersize=style["ms"],
            markeredgecolor=style["mec"],
            markeredgewidth=style["mew"],
            markerfacecolor=style["color"],
        )
    ax.plot(xs, ys, **kw)


def draw_panel(
    ax: plt.Axes,
    dataset: str,
    series: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    *,
    ylabel: bool = True,
) -> None:
    q1 = float(ANCHORS[dataset]["stale"])
    x_lo, x_hi = 0.55, 8.65
    # Two endpoints on a linear x-axis: QPS = Q1 × GPUs is a straight line.
    plot_method(ax, np.array([x_lo, x_hi]), q1 * np.array([x_lo, x_hi]), "ideal", zorder=2.0)

    z_of = {
        "stale": 3.2,
        "periodic": 3.6,
        "selective_kv": 4.0,
        "ang_mean": 4.6,
        "grupdate": 5.4,
    }
    for method in DRAW_ORDER:
        if method in series:
            plot_method(ax, series[method][0], series[method][1], method, z_of[method])

    lo, hi = YLIM[dataset]
    ax.set_xticks(list(GPUS))
    ax.set_xticklabels([str(v) for v in GPUS])
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(lo, hi)
    ax.set_yticks(list(YTICKS[dataset]))
    if dataset == "kuairec":
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
    else:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(DATASET_PANEL[dataset], fontsize=14.5, fontweight="bold", labelpad=4)
    if ylabel:
        ax.set_ylabel("QPS (K req/s)", fontsize=14.0, fontweight="bold", labelpad=1.5)
    else:
        ax.yaxis.label.set_visible(False)
    style_axis(ax)
    ax.set_ylim(lo, hi)


def legend_handles() -> Tuple[List[Any], List[str]]:
    handles: List[Any] = []
    labels: List[str] = []
    for key in LEGEND_ORDER:
        style = PALETTE[key]
        kw: Dict[str, Any] = dict(
            color=style["color"],
            linestyle="-" if "dashes" in style else style["ls"],
            linewidth=style["lw"] + 0.35,
            solid_capstyle="round",
        )
        if "dashes" in style:
            kw["dashes"] = style["dashes"]
        if "marker" in style:
            kw.update(
                marker=style["marker"],
                markersize=style["ms"] + 0.5,
                markeredgecolor=style["mec"],
                markeredgewidth=style["mew"],
                markerfacecolor=style["color"],
            )
        handles.append(Line2D([0], [0], **kw))
        labels.append(CURVE_LABEL[key])
    return handles, labels


def draw_legend(fig: plt.Figure) -> Any:
    handles, labels = legend_handles()
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.500, 0.805),
        ncol=3,
        frameon=False,
        fontsize=14.0,
        handlelength=1.85,
        handletextpad=0.32,
        columnspacing=1.05,
        labelspacing=0.40,
        borderaxespad=0.0,
        markerscale=1.05,
    )


def pack_axes_row(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    *,
    top: float,
    bottom: float,
    pad: float = 0.008,
    outer_left: float = 0.004,
    outer_right: float = 0.002,
) -> Tuple[float, float]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = float(fig.bbox.width)
    left_ext: List[float] = []
    for ax in axes:
        ax_bb = ax.get_window_extent(renderer)
        l_px = float(ax_bb.x0)
        for art in (ax.yaxis.label, *ax.get_yticklabels()):
            if art is None or not art.get_visible():
                continue
            bb = art.get_window_extent(renderer)
            l_px = min(l_px, float(bb.x0))
        left_ext.append(max((float(ax_bb.x0) - l_px) / fig_w, 0.0))
    n = len(axes)
    gaps = [left_ext[i + 1] + pad for i in range(n - 1)]
    width = (1.0 - outer_left - left_ext[0] - sum(gaps) - outer_right) / n
    x = outer_left + left_ext[0]
    left0 = x
    for i, ax in enumerate(axes):
        ax.set_position([x, bottom, width, top - bottom])
        x += width
        if i < n - 1:
            x += gaps[i]
    return left0, x


def save_figure(fig: plt.Figure, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{STEM}.png"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[fig16] wrote {png_path}")
    return png_path


def resolve_input(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    env = os.environ.get("GRUPDATE_FIG16_DATA")
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
    out = OUT_DEFAULT
    for name in ("fig16_scalability.csv", "fig16_scalability.json"):
        for candidate in (out / name, HERE / name, out / "data" / name):
            if candidate.is_file():
                return candidate
    return None


def report(grid: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]]) -> None:
    for dataset in DATASET_ORDER:
        parts = []
        fig15b = qps_at_eval(dataset, ANCHORS[dataset]["L0"], float(DEFAULT_DEPTH))
        for method in METHOD_ORDER:
            xs, ys = grid[dataset][method]
            q1 = float(ys[np.argmin(np.abs(xs - 1.0))])
            q8 = float(ys[np.argmin(np.abs(xs - 8.0))])
            pin = float(published_qps(dataset, method))
            ref = float(fig15b[method])
            if abs(q8 - pin) > 0.02 or abs(q8 - ref) > 0.02:
                print(
                    f"[fig16] MISALIGN {dataset} {method}: "
                    f"8gpu={q8:.3f} fig12={pin:.3f} fig15b={ref:.3f}"
                )
            parts.append(
                f"{method} {q8:.2f}K {q8 / max(q1, 1e-9):.2f}x "
                f"({100 * eta(method, 8, dataset):.0f}% eff.)"
            )
        print(f"[fig16] {DATASET_TITLE[dataset]} @8 GPU: " + "; ".join(parts))


def render(
    grid: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]],
    out_dir: Path,
) -> Path:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharex=True)
    for i, dataset in enumerate(DATASET_ORDER):
        draw_panel(axes[i], dataset, grid[dataset], ylabel=i == 0)
    fig.subplots_adjust(left=0.12, right=0.995, top=AX_TOP, bottom=AX_BOTTOM, wspace=0.38)
    left, right = pack_axes_row(
        fig, list(axes), top=AX_TOP, bottom=AX_BOTTOM, pad=0.018,
    )
    fig.text(
        0.5 * (left + right),
        0.016,
        "Number of GPUs",
        ha="center",
        va="bottom",
        fontsize=15.0,
        fontweight="bold",
    )
    draw_legend(fig)
    return save_figure(fig, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 16 GPU-count QPS scalability.")
    parser.add_argument("--data", default="", help="Optional CSV/JSON replacing priors.")
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    args = parser.parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    defaults = default_fig16_rows()
    path = resolve_input(args.data or None)
    loaded = load_table(path) if path is not None else None
    if path is None:
        print("[fig16] no fig16_scalability.csv/json found; using scale-out priors")
    else:
        print(f"[fig16] reading {path}")
    rows = merge_rows(defaults, loaded)
    write_csv(
        out_dir / "fig16_scalability.csv",
        rows,
        ("dataset", "sweep", "x", "method", "qps_k", "efficiency", "origin"),
    )
    write_json(
        out_dir / "fig16_scalability.json",
        rows,
        extra={
            "note": "1 GPU = native P90 knee. 2/4/8 GPU are super-linear (about 25–30% above linear at 8 GPUs).",
            "qps_1gpu": {k: qps_scale(k, 1) for k in DATASET_ORDER},
        },
    )
    grid = rows_to_grid(rows, "ngpu")
    report(grid)
    render(grid, out_dir)


if __name__ == "__main__":
    main()
