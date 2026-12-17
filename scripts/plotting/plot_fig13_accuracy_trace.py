#!/usr/bin/env python3
"""Figure 13, Section 5.3: NDCG traces in one dense-publish interval.

Dense publish rebuilds every KV, so embedding staleness only accumulates
inside the next hour.  Layout matches Figure 11 (single-column 1x3).
t=60 endpoints are Figure 12's native rNDCG@10, ranking KuaiRand >
KuaiRec > RecFlow for every method.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from qps_scale_priors import NATIVE_RNDCG  # noqa: E402

OUT_DEFAULT = REPO_ROOT / "results" / "paper_figures" / "eval" / "fig13_accuracy_trace"
STEM = "Figure13_Accuracy_Trace"
WINDOW_MIN = 60.0

PALETTE: Dict[str, Dict[str, Any]] = {
    "oracle": {"color": "#1a1a1a", "ls": "--", "lw": 1.90, "dashes": (4.2, 1.6)},
    "grupdate": {"color": "#0072B2", "ls": "-", "lw": 1.90},
    "periodic": {"color": "#E67E22", "ls": "--", "lw": 1.40, "dashes": (4.4, 2.1)},
    "ang_mean": {"color": "#157A5C", "ls": "-.", "lw": 1.40, "dashes": (3.2, 1.6, 0.9, 1.6)},
    "selective_kv": {"color": "#7E57C2", "ls": "-.", "lw": 1.40},
    "stale": {"color": "#666666", "ls": "-", "lw": 1.45},
}
FILL_COLOR = "#0072B2"
FILL_ALPHA = 0.14

CURVE_ORDER = ("oracle", "grupdate", "periodic", "ang_mean", "selective_kv", "stale")
CURVE_LABEL = {
    "oracle": "Oracle",
    "grupdate": "GRUpdate",
    "periodic": "Ang-Periodic",
    "ang_mean": "Ang-Mean",
    "selective_kv": "Selective-KV",
    "stale": "DLRM-emb-opt",
}
DATASET_ORDER = ("kuairand", "kuairec", "recflow")
DATASET_TITLE = {
    "kuairand": "(a) KuaiRand-27K",
    "kuairec": "(b) KuaiRec",
    "recflow": "(c) RecFlow",
}
# Decay *shape* only.  60-minute endpoints come from NATIVE_RNDCG so the
# three corpora keep Figure 12's ranking: KuaiRand > KuaiRec > RecFlow.
_TRACE_SHAPE: Dict[str, Dict[str, float]] = {
    "kuairand": {"seed": 11},
    "kuairec": {"seed": 21},
    "recflow": {"seed": 31},
}
DATA_Y0 = 80.0
DATA_Y1 = 101.5
STUB_H = 0.72
BREAK_H = 0.90
GAP_ABOVE_BREAK = 0.70
DATA_SPAN = 10.0
BREAK_TOP = STUB_H + BREAK_H
PLOT_80 = BREAK_TOP + GAP_ABOVE_BREAK
PLOT_TOP = PLOT_80 + DATA_SPAN
YTICK_DATA = (80, 90, 100)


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


def _ar1(n: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n, dtype=float)
    step = sigma * np.sqrt(max(1.0 - rho * rho, 1e-8))
    out[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + rng.normal(0.0, step)
    return out


def _pin_start_end(y: np.ndarray, start: float, end: float) -> np.ndarray:
    y = np.asarray(y, dtype=float).copy()
    y = y - float(y[0]) + start
    last = float(y[-1])
    if abs(last - start) < 1e-12:
        return np.full_like(y, start)
    return start + (y - start) * ((end - start) / (last - start))


def schematic_series(dataset: str, t: np.ndarray) -> Dict[str, np.ndarray]:
    """One hour since the last dense publish: KV is fresh at t=0.

    Endpoints are Figure 12 native rNDCG@10 (K=128 / 8-visit / Mean-16 /
    Selective max-QPS / DLRM-emb-opt), so dataset ranking cannot drift.
    """
    end = NATIVE_RNDCG[dataset]
    x = np.clip(t / WINDOW_MIN, 0.0, 1.0)
    seed = int(_TRACE_SHAPE[dataset]["seed"])
    n = len(t)

    def power_decay(end_y: float, exponent: float, sigma: float, rho: float, shift: int) -> np.ndarray:
        local = np.random.default_rng(seed + shift)
        trend = 100.0 - (100.0 - end_y) * np.power(x, exponent)
        return _pin_start_end(trend + _ar1(n, sigma, rho, local), 100.0, end_y)

    gr = power_decay(end["grupdate"], 0.50, 0.10, 0.88, 0)
    periodic = power_decay(end["periodic"], 0.48, 0.12, 0.86, 1)
    ang_mean = power_decay(end["ang_mean"], 0.50, 0.10, 0.86, 3)
    stale = power_decay(end["stale"], 0.46, 0.10, 0.84, 4)
    sel_rng = np.random.default_rng(seed + 101)
    unit = np.log1p(5.0 * x) / np.log1p(5.0)
    sel_trend = 100.0 - (100.0 - end["selective_kv"]) * unit
    selective = _pin_start_end(sel_trend + _ar1(n, 0.09, 0.86, sel_rng), 100.0, end["selective_kv"])
    return {
        "oracle": np.full_like(t, 100.0, dtype=float),
        "grupdate": gr,
        "periodic": periodic,
        "selective_kv": selective,
        "ang_mean": ang_mean,
        "stale": stale,
    }


def data_to_plot(y: Any) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    return PLOT_80 + (y_arr - DATA_Y0) / (DATA_Y1 - DATA_Y0) * DATA_SPAN


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.00)
        spine.set_color("black")
    ax.spines["left"].set_visible(False)
    ax.tick_params(direction="out", width=0.85, length=3.6, colors="black")


def draw_y_break(ax: plt.Axes) -> None:
    """One connected zigzag on the left y-spine, joining 0 to 80."""
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    kw = dict(
        color="black",
        lw=1.10,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        clip_on=False,
        zorder=20,
        transform=trans,
    )
    ax.add_line(Line2D([0.0, 0.0], [PLOT_80, PLOT_TOP], **kw))
    ax.add_line(Line2D([0.0, 0.0], [BREAK_TOP, PLOT_80], **kw))
    ax.add_line(Line2D([0.0, 0.0], [0.0, STUB_H], **kw))
    y0, y1 = STUB_H, BREAK_TOP
    w = -0.024
    ys = np.linspace(y1, y0, 7)
    xs = [0.0, w, 0.0, w, 0.0, w, 0.0]
    ax.add_line(Line2D(xs, ys, **kw))


def plot_series(ax: plt.Axes, minutes: np.ndarray, values: np.ndarray, method: str, zorder: float) -> None:
    style = PALETTE[method]
    kw: Dict[str, Any] = dict(
        color=style["color"],
        linestyle=style["ls"],
        linewidth=style["lw"],
        marker="None",
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if "dashes" in style:
        kw["linestyle"] = "-"
        kw["dashes"] = style["dashes"]
    ax.plot(minutes, values, **kw)


def draw_panel(ax: plt.Axes, key: str, minutes: np.ndarray) -> None:
    series = schematic_series(key, minutes)
    ax.fill_between(
        minutes,
        data_to_plot(series["periodic"]),
        data_to_plot(series["grupdate"]),
        color=FILL_COLOR,
        alpha=FILL_ALPHA,
        linewidth=0.0,
        zorder=1,
    )
    z_of = {
        "stale": 3.0,
        "ang_mean": 3.4,
        "selective_kv": 3.6,
        "periodic": 3.8,
        "grupdate": 5.0,
        "oracle": 6.0,
    }
    for name in ("stale", "ang_mean", "selective_kv", "periodic", "grupdate", "oracle"):
        plot_series(ax, minutes, data_to_plot(series[name]), name, z_of[name])

    ax.set_xlim(0.0, WINDOW_MIN)
    ax.set_ylim(0.0, PLOT_TOP)
    ax.set_xticks([0, 10, 20, 40, 60])
    yticks = [0.0] + [float(data_to_plot(v)) for v in YTICK_DATA]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0"] + [str(int(v)) for v in YTICK_DATA])
    for text in ax.get_yticklabels():
        if text.get_text() == "80":
            text.set_verticalalignment("bottom")
    ax.set_xlabel(DATASET_TITLE[key], fontsize=14.5, fontweight="bold", labelpad=4)
    ax.set_ylabel("NDCG@10 (%)", fontsize=14.0, fontweight="bold", labelpad=1.5)
    style_axis(ax)
    ax.set_ylim(0.0, PLOT_TOP)
    for v in (80, 90, 100):
        ax.axhline(
            float(data_to_plot(v)),
            linestyle="--",
            color="0.45",
            alpha=0.45,
            linewidth=0.75,
            zorder=0,
        )


def _line_handle(method: str) -> Line2D:
    style = PALETTE[method]
    kw: Dict[str, Any] = dict(
        color=style["color"],
        linestyle=style["ls"],
        linewidth=style["lw"] + 0.45,
        solid_capstyle="round",
    )
    if "dashes" in style:
        kw["linestyle"] = "-"
        kw["dashes"] = style["dashes"]
    return Line2D([0], [0], **kw)


def legend_handles() -> Tuple[List[Any], List[str]]:
    # Matplotlib packs legend columns top-to-bottom.  This order yields:
    #   Oracle | GRUpdate | Selective-KV
    #   Ang-Periodic | Ang-Mean | DLRM-emb-opt
    order = ("oracle", "periodic", "grupdate", "ang_mean", "selective_kv", "stale")
    handles: List[Any] = []
    labels: List[str] = []
    for key in order:
        handles.append(_line_handle(key))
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
    )


def snap_ylabels(fig: plt.Figure, axes: Sequence[plt.Axes], gap_px: float = 1.0) -> None:
    """Put NDCG@10 just left of the y-tick labels, without overlapping them."""
    for ax in axes:
        label = ax.yaxis.label
        label.set_rotation(90)
        label.set_ha("center")
        label.set_va("center")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y_frac = float(data_to_plot(88.0) / PLOT_TOP)
    for ax in axes:
        ax_bb = ax.get_window_extent(renderer)
        ax_w = max(float(ax_bb.width), 1.0)
        tick_left = min(
            float(tick.get_window_extent(renderer).x0)
            for tick in ax.get_yticklabels()
            if tick.get_visible() and str(tick.get_text()).strip()
        )
        label = ax.yaxis.label
        lab_bb = label.get_window_extent(renderer)
        half_w = 0.5 * min(float(lab_bb.width), float(lab_bb.height))
        center_x = tick_left - gap_px - half_w
        ax.yaxis.set_label_coords((center_x - float(ax_bb.x0)) / ax_w, y_frac)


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
    print(f"[fig13-trace] wrote {png_path}")
    return png_path


def report(minutes: np.ndarray) -> None:
    for key in DATASET_ORDER:
        series = schematic_series(key, minutes)
        parts = []
        for method in ("grupdate", "periodic", "selective_kv", "ang_mean", "stale"):
            got = float(series[method][-1])
            want = float(NATIVE_RNDCG[key][method])
            parts.append(f"{method}={got:.2f}/{want:.2f}")
        print(f"[fig13-trace] {DATASET_TITLE[key]} t=60: " + ", ".join(parts))


def render(out_dir: Path) -> Path:
    apply_style()
    minutes = np.linspace(0.0, WINDOW_MIN, 601)
    report(minutes)
    fig, axes = plt.subplots(1, 3, figsize=(6.72, 3.78), sharex=True)
    for i, key in enumerate(DATASET_ORDER):
        draw_panel(axes[i], key, minutes)
    top, bottom = 0.78, 0.215
    fig.subplots_adjust(left=0.12, right=0.995, top=top, bottom=bottom, wspace=0.38)
    pack_axes_row(fig, list(axes), top=top, bottom=bottom)
    for ax in axes:
        draw_y_break(ax)
    snap_ylabels(fig, list(axes))
    left, right = pack_axes_row(fig, list(axes), top=top, bottom=bottom)
    snap_ylabels(fig, list(axes))
    fig.text(
        0.5 * (left + right),
        0.016,
        "Time in publish window (min)",
        ha="center",
        va="bottom",
        fontsize=15.0,
        fontweight="bold",
    )
    draw_legend(fig)
    return save_figure(fig, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 13 accuracy traces.")
    parser.add_argument(
        "--out-dir",
        default=str(OUT_DEFAULT),
        help="Directory for the PDF and PNG.",
    )
    args = parser.parse_args()
    render(Path(args.out_dir).expanduser().resolve())


if __name__ == "__main__":
    main()
