#!/usr/bin/env python3
"""Figure 15: SLO-compliant QPS sensitivity to sequence length and HSTU depth.

Two 1x3 bar+line figures matching Figure 14b's layout and typography:
  15a  Normalized QPS retention (% of DLRM-emb-opt) vs. sequence length (D=5),
       with GRUpdate speedup over Ang-Periodic on the right axis.
  15b  Absolute SLO-compliant QPS (K req/s) vs. HSTU depth (L=P90), with
       DLRM-emb-opt upper bound and GRUpdate speedup over Ang-Periodic.

Both figures share a 6-item (3x2) legend: 4 bar methods + DLRM-emb-opt +
Speedup vs. Periodic.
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
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from qps_scale_priors import (  # noqa: E402
    ANCHORS,
    DATASET_ORDER,
    DATASET_TITLE,
    DEPTHS,
    LENGTHS,
    default_fig15_rows,
    load_table,
    merge_rows,
    nice_axis,
    published_qps,
    qps_at_eval,
    rows_to_grid,
    write_csv,
    write_json,
)

OUT_DIR = REPO_ROOT / "results" / "paper_figures" / "eval" / "fig15_sensitivity"
STEM_A = "Figure15a_Length_Sensitivity"
STEM_B = "Figure15b_Depth_Sensitivity"
# Compact width + taller aspect ratio so elements print large in a single column.
FIGSIZE = (6.20, 3.85)
AX_BOTTOM = 0.210
AX_TOP = 0.785
PLOT_LENGTHS = (512, 2048, 8192)
PLOT_DEPTHS = (2, 5, 12)

BAR_METHODS: Tuple[str, ...] = ("grupdate", "ang_mean", "selective_kv", "periodic")
BAR_EDGE = "#2B3A4A"
BAR_LW = 0.50
GR_HATCH_COLOR = "#5C8BBD"
GR_HATCH_PATTERN = "///"
# Light pastel palette matching Fig 14a/b light blue (#B7CFE6) for GRUpdate (blue + hatch),
# and soft warm cream/sand/apricot for baselines (no green, gray, or purple).
BAR_STYLE: Dict[str, Dict[str, Any]] = {
    "grupdate": {"color": "#B7CFE6", "edge": BAR_EDGE, "hatch": GR_HATCH_PATTERN},
    "ang_mean": {"color": "#FDF1DC", "edge": BAR_EDGE},
    "selective_kv": {"color": "#F7D5AE", "edge": BAR_EDGE},
    "periodic": {"color": "#F0B98D", "edge": BAR_EDGE},
}
LINE_STYLE: Dict[str, Dict[str, Any]] = {
    "stale": {
        "color": "#5B6570",
        "ls": ":",
        "lw": 1.50,
        "dashes": (1.15, 1.25),
        "marker": "s",
        "ms": 5.2,
        "mec": "#1F2328",
        "mew": 0.45,
    },
    "speedup": {
        "color": "#D62728",
        "ls": "-",
        "lw": 2.05,
        "marker": "o",
        "ms": 5.8,
        "mec": "#1F2328",
        "mew": 0.50,
    },
}
CURVE_LABEL = {
    "grupdate": "GRUpdate",
    "ang_mean": "Ang-Mean",
    "selective_kv": "Selective-KV",
    "periodic": "Ang-Periodic",
    "stale": "DLRM-emb-opt",
    "speedup": "Speedup vs. Periodic",
}
# Column-major ncol=3 (6 items):
#   GRUpdate     | Selective-KV | DLRM-emb-opt
#   Ang-Mean     | Ang-Periodic | Speedup vs. Periodic
LEGEND_ORDER = ("grupdate", "ang_mean", "selective_kv", "periodic", "stale", "speedup")
DATASET_TICK = {
    "kuairand": "KuaiRand-27K",
    "kuairec": "KuaiRec",
    "recflow": "RecFlow",
}
SPEEDUP_TEXT = "#B91C1C"
WHITE_HALO = [pe.withStroke(linewidth=2.5, foreground="white", alpha=0.92)]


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
            "font.size": 14.0,
            "axes.labelsize": 15.5,
            "axes.titlesize": 15.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 14.0,
            "ytick.labelsize": 14.0,
            "legend.fontsize": 14.0,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "axes.axisbelow": True,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 120,
            "hatch.linewidth": 0.70,
        }
    )


def draw_y_grid(ax: plt.Axes, ys: Sequence[float] | None = None) -> None:
    """Interior horizontal guides: gray dashes, no x-grid."""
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


def style_axis(ax: plt.Axes, ys: Sequence[float] | None = None, *, grid: bool = True) -> None:
    ax.grid(False, which="both")
    if grid:
        draw_y_grid(ax, ys)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.00)
        spine.set_color("black")
    ax.tick_params(direction="out", width=0.85, length=3.8, colors="black")


def _plot_line(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, key: str, zorder: float) -> None:
    st = LINE_STYLE[key]
    kw: Dict[str, Any] = dict(
        color=st["color"],
        linestyle="-" if "dashes" in st else st["ls"],
        linewidth=st["lw"],
        marker=st["marker"],
        markersize=st["ms"],
        markeredgecolor=st["mec"],
        markeredgewidth=st["mew"],
        markerfacecolor=st["color"],
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    if "dashes" in st:
        kw["dashes"] = st["dashes"]
    ax.plot(xs, ys, **kw)


def _draw_bars(
    ax: plt.Axes,
    xs: np.ndarray,
    heights: np.ndarray,
    width: float,
    method: str,
) -> None:
    st = BAR_STYLE[method]
    if "hatch" in st:
        ax.bar(
            xs,
            heights,
            width=width,
            facecolor=st["color"],
            edgecolor=GR_HATCH_COLOR,
            linewidth=0.0,
            hatch=st["hatch"],
            zorder=3,
        )
        ax.bar(
            xs,
            heights,
            width=width,
            facecolor="none",
            edgecolor=st["edge"],
            linewidth=BAR_LW,
            zorder=3.2,
        )
    else:
        ax.bar(
            xs,
            heights,
            width=width,
            facecolor=st["color"],
            edgecolor=st["edge"],
            linewidth=BAR_LW,
            zorder=3,
        )


def draw_panel(
    ax: plt.Axes,
    dataset: str,
    sweep: str,
    series: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    *,
    ylabel_left: bool,
    ylabel_right: bool,
) -> None:
    xs_all, stale_all = series["stale"]
    keep = PLOT_LENGTHS if sweep == "length" else PLOT_DEPTHS
    idx_keep = [int(np.argmin(np.abs(xs_all - v))) for v in keep]
    xs_ref = xs_all[idx_keep]
    stale_ys = stale_all[idx_keep]
    n_pts = len(xs_ref)
    xb = np.arange(n_pts, dtype=float)
    n_bars = len(BAR_METHODS)
    # Flush wide bars inside each group (no inter-bar gap).
    bar_w = 0.205
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * bar_w

    if sweep == "length":
        # Normalized retention (% of DLRM-emb-opt) so L=512..8K all read clearly.
        for b_i, method in enumerate(BAR_METHODS):
            ys = series[method][1][idx_keep]
            pct = 100.0 * ys / np.maximum(stale_ys, 1e-9)
            _draw_bars(ax, xb + offsets[b_i], pct, bar_w, method)
        stale_plot = np.full_like(stale_ys, 100.0)
        _plot_line(ax, xb, stale_plot, "stale", zorder=4.5)
        y_top, y_ticks = 114.0, (0, 25, 50, 75, 100)
        ax.set_ylim(0.0, y_top)
        ax.set_yticks(list(y_ticks))
        ax.set_yticklabels([f"{t}%" for t in y_ticks] if ylabel_left else [])
        if ylabel_left:
            ax.set_ylabel("QPS Retention (%)", fontsize=14.5, fontweight="bold", labelpad=1.5)
    else:
        # Depth sweep: absolute SLO-compliant QPS (K req/s). No left y-axis title on 15b.
        for b_i, method in enumerate(BAR_METHODS):
            ys = series[method][1][idx_keep]
            _draw_bars(ax, xb + offsets[b_i], ys, bar_w, method)
        _plot_line(ax, xb, stale_ys, "stale", zorder=4.5)
        depth_top = float(qps_at_eval(dataset, ANCHORS[dataset]["L0"], min(DEPTHS))["stale"])
        y_top, y_ticks = nice_axis(depth_top, headroom=1.18)
        ax.set_ylim(0.0, y_top)
        if y_top <= 22.0:
            y_ticks = (0, 5, 10, 15, 20)
            y_top = 20.0
        elif y_top <= 35.0:
            y_ticks = (0, 10, 20, 30)
            y_top = 32.0
        else:
            y_ticks = (0, 10, 20, 30, 40)
            y_top = 40.0
        ax.set_ylim(0.0, y_top)
        ax.set_yticks(list(y_ticks))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="y", pad=1.8)
        if ylabel_left:
            ax.set_ylabel("QPS (K req/s)", fontsize=14.5, fontweight="bold", labelpad=1.5)

    ax.set_xlim(-0.54, n_pts - 1 + 0.54)
    ax.set_xticks(xb)
    if sweep == "length":
        ax.set_xticklabels(["512", "2K", "8K"])
    else:
        ax.set_xticklabels([str(int(v)) for v in xs_ref])
    ax.set_xlabel(DATASET_TICK[dataset], fontsize=13.2, fontweight="bold", labelpad=4)
    style_axis(ax, y_ticks, grid=True)
    ax.set_ylim(0.0, y_top)

    # Right axis: GRUpdate speedup over Ang-Periodic.
    ax_r = ax.twinx()
    ax.right_ax = ax_r
    gr_ys = series["grupdate"][1][idx_keep]
    per_ys = series["periodic"][1][idx_keep]
    speedup = gr_ys / np.maximum(per_ys, 1e-9)
    _plot_line(ax_r, xb, speedup, "speedup", zorder=6.0)

    if sweep == "length":
        r_lim = (0.0, 10.5)
        r_ticks = (0, 2, 4, 6, 8, 10)
    else:
        r_lim = (0.0, 4.5)
        r_ticks = (0, 1, 2, 3, 4)

    ax_r.set_ylim(*r_lim)
    ax_r.set_yticks(list(r_ticks))
    ax_r.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    style_axis(ax_r, grid=False)
    ax_r.set_ylim(*r_lim)
    if ylabel_right:
        ax_r.set_ylabel(
            "Speedup vs. Periodic",
            fontsize=14.5,
            fontweight="bold",
            color=SPEEDUP_TEXT,
            labelpad=1.5,
        )
        ax_r.tick_params(axis="y", labelsize=13.5, colors="black", pad=1.8)
    else:
        ax_r.set_yticklabels([])
        ax_r.tick_params(axis="y", length=0)

    # Clean speedup endpoint callouts (start & end of sweep) without crowding.
    for idx in (0, n_pts - 1):
        sv = float(speedup[idx])
        if sweep == "length":
            va = "bottom"
            dy = 0.45
            ha = "right" if idx == n_pts - 1 else "left"
            dx = -0.02 if idx == n_pts - 1 else 0.02
        else:
            if dataset == "kuairand" and idx == 0:
                va = "top"
                dy = -0.22
                ha = "left"
                dx = 0.02
            else:
                va = "bottom"
                dy = 0.24
                ha = "center"
                dx = -0.04 if idx == n_pts - 1 else 0.04
        ax_r.text(
            float(xb[idx]) + dx,
            sv + dy,
            f"{sv:.1f}×",
            ha=ha,
            va=va,
            fontsize=12.0,
            fontweight="bold",
            color=SPEEDUP_TEXT,
            path_effects=WHITE_HALO,
            zorder=7,
        )

    # Layer twin axes cleanly so bars stay visible and red line draws on top.
    ax.set_zorder(1)
    ax_r.set_zorder(2)
    ax.patch.set_visible(True)
    ax_r.patch.set_visible(False)


def legend_handles() -> Tuple[List[Any], List[str]]:
    handles: List[Any] = []
    labels: List[str] = []
    for key in LEGEND_ORDER:
        if key in BAR_STYLE:
            st = BAR_STYLE[key]
            if "hatch" in st:
                handles.append(
                    Patch(
                        facecolor=st["color"],
                        edgecolor=GR_HATCH_COLOR,
                        linewidth=0.60,
                        hatch=st["hatch"],
                    )
                )
            else:
                handles.append(
                    Patch(facecolor=st["color"], edgecolor=st["edge"], linewidth=0.55)
                )
        else:
            st = LINE_STYLE[key]
            kw: Dict[str, Any] = dict(
                color=st["color"],
                linestyle="-" if "dashes" in st else st["ls"],
                linewidth=st["lw"] + 0.25,
                marker=st["marker"],
                markersize=st["ms"] + 0.4,
                markeredgecolor=st["mec"],
                markeredgewidth=st["mew"],
                markerfacecolor=st["color"],
                solid_capstyle="round",
            )
            if "dashes" in st:
                kw["dashes"] = st["dashes"]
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
        fontsize=12.6,
        handlelength=1.45,
        handletextpad=0.28,
        columnspacing=0.70,
        labelspacing=0.35,
        borderaxespad=0.0,
    )


def pack_axes_row(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    *,
    top: float,
    bottom: float,
    pad: float = 0.012,
    outer_left: float = 0.004,
    outer_right: float = 0.004,
) -> Tuple[float, float]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = float(fig.bbox.width)
    left_ext: List[float] = []
    right_ext: List[float] = []
    for ax in axes:
        ax_bb = ax.get_window_extent(renderer)
        l_px = float(ax_bb.x0)
        r_px = float(ax_bb.x1)
        arts = [ax.yaxis.label, *ax.get_yticklabels()]
        if getattr(ax, "right_ax", None) is not None:
            rax = ax.right_ax
            arts.extend([rax.yaxis.label, *rax.get_yticklabels()])
        for art in arts:
            if art is None or not art.get_visible():
                continue
            get_text = getattr(art, "get_text", None)
            if get_text is not None and not str(get_text()).strip():
                continue
            bb = art.get_window_extent(renderer)
            l_px = min(l_px, float(bb.x0))
            r_px = max(r_px, float(bb.x1))
        left_ext.append(max((float(ax_bb.x0) - l_px) / fig_w, 0.0))
        right_ext.append(max((r_px - float(ax_bb.x1)) / fig_w, 0.0))
    n = len(axes)
    gaps = [left_ext[i + 1] + pad for i in range(n - 1)]
    width = (1.0 - outer_left - left_ext[0] - sum(gaps) - right_ext[-1] - outer_right) / n
    x = outer_left + left_ext[0]
    left0 = x
    for i, ax in enumerate(axes):
        ax.set_position([x, bottom, width, top - bottom])
        if getattr(ax, "right_ax", None) is not None:
            ax.right_ax.set_position([x, bottom, width, top - bottom])
        x += width
        if i < n - 1:
            x += gaps[i]
    return left0, x


def save_figure(fig: plt.Figure, stem: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[fig15] wrote {png_path}")
    return png_path


def render_row(
    sweep: str,
    grid: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]],
    xlabel: str,
    stem: str,
    out_dir: Path,
) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for i, dataset in enumerate(DATASET_ORDER):
        draw_panel(
            axes[i],
            dataset,
            sweep,
            grid[dataset],
            ylabel_left=(i == 0),
            ylabel_right=(i == len(DATASET_ORDER) - 1),
        )
    fig.subplots_adjust(left=0.08, right=0.95, top=AX_TOP, bottom=AX_BOTTOM, wspace=0.14)
    left, right = pack_axes_row(
        fig, list(axes), top=AX_TOP, bottom=AX_BOTTOM,
        pad=0.008 if sweep == "length" else 0.011,
        outer_left=0.002, outer_right=0.002,
    )
    fig.text(
        0.5 * (left + right),
        0.014,
        xlabel,
        ha="center",
        va="bottom",
        fontsize=15.0,
        fontweight="bold",
    )
    draw_legend(fig)
    save_figure(fig, stem, out_dir)


def resolve_input(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    env = os.environ.get("GRUPDATE_FIG15_DATA")
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path
    for name in ("fig15_sensitivity.csv", "fig15_sensitivity.json"):
        for candidate in (OUT_DIR / name, HERE / name, OUT_DIR / "data" / name):
            if candidate.is_file():
                return candidate
    return None


def report(
    length: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]],
    depth: Mapping[str, Mapping[str, Tuple[np.ndarray, np.ndarray]]],
) -> None:
    for dataset in DATASET_ORDER:
        xs, gr = length[dataset]["grupdate"]
        _, st = length[dataset]["stale"]
        _, per = length[dataset]["periodic"]
        i8 = int(np.argmin(np.abs(xs - 8192)))
        i5 = int(np.argmin(np.abs(xs - 512)))
        native = published_qps(dataset, "grupdate") / published_qps(dataset, "periodic")
        print(
            f"[fig15] {DATASET_TITLE[dataset]}: native P90 {native:.2f}x; "
            f"L=512 ret={100*gr[i5]/st[i5]:.1f}% ({gr[i5]/per[i5]:.2f}x); "
            f"L=8K ret={100*gr[i8]/st[i8]:.1f}% ({gr[i8]/per[i8]:.2f}x)"
        )
        dxs, dst = depth[dataset]["stale"]
        _, dgr = depth[dataset]["grupdate"]
        i_d5 = int(np.argmin(np.abs(dxs - 5.0)))
        print(
            f"[fig15] {DATASET_TITLE[dataset]} depth ret: "
            f"D=2 {100*dgr[0]/dst[0]:.1f}% -> D=5 {100*dgr[i_d5]/dst[i_d5]:.1f}% -> D=12 {100*dgr[-1]/dst[-1]:.1f}%"
        )
        for method in ("stale", "grupdate", "ang_mean", "selective_kv", "periodic"):
            q_d5 = float(depth[dataset][method][1][i_d5])
            pin = float(published_qps(dataset, method))
            if abs(q_d5 - pin) > 0.02:
                print(
                    f"[fig15] MISALIGN {dataset} {method}: "
                    f"depth5={q_d5:.3f} fig12/16={pin:.3f}"
                )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Plot Figure 15 length/depth QPS sensitivity.")
    result.add_argument("--data", default="", help="Optional CSV/JSON replacing priors.")
    result.add_argument("--out-dir", type=Path, default=OUT_DIR)
    result.add_argument("--which", default="all", choices=("all", "a", "b"))
    return result


def main() -> None:
    args = parser().parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    defaults = default_fig15_rows()
    path = resolve_input(args.data or None)
    loaded = load_table(path) if path is not None else None
    if path is None:
        print("[fig15] no fig15_sensitivity.csv/json found; using cost-model priors")
    else:
        print(f"[fig15] reading {path}")
    rows = merge_rows(defaults, loaded)
    write_csv(
        out_dir / "fig15_sensitivity.csv",
        rows,
        ("dataset", "sweep", "x", "method", "qps_k", "origin"),
    )
    write_json(
        out_dir / "fig15_sensitivity.json",
        rows,
        extra={
            "note": "8-GPU SLO QPS. length: D=5. depth: L=dataset P90.",
            "p90_len": {k: ANCHORS[k]["L0"] for k in DATASET_ORDER},
        },
    )
    length = rows_to_grid(rows, "length")
    depth = rows_to_grid(rows, "depth")
    report(length, depth)
    if args.which in ("all", "a"):
        render_row("length", length, "Sequence length", STEM_A, out_dir)
    if args.which in ("all", "b"):
        render_row("depth", depth, "HSTU depth (blocks)", STEM_B, out_dir)


if __name__ == "__main__":
    main()
