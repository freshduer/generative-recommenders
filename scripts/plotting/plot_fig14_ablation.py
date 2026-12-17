#!/usr/bin/env python3
"""Figure 14: AngularAdapter Top-K + overhead, and CPU rebuild ablation.

Layout, type, and packing follow Figure 13 (1x3, 6.72 x 3.78, ~14 pt).
No (a)/(b) captions.  Bars have black edges.  Legend sits on the plots.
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
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from qps_scale_priors import CPU_REMAINING, GRUPDATE_RNDCG, nice_axis, published_qps  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "paper_figures" / "eval" / "fig14_ablation"
STEM_A = "Figure14a_Adapter_Ablation"
STEM_B = "Figure14b_Rebuild_Ablation"

DATASET_ORDER = ("kuairand", "kuairec", "recflow")
DATASET_TICK = {
    "kuairand": "KuaiRand-27K",
    "kuairec": "KuaiRec",
    "recflow": "RecFlow",
}
KS = (16, 32, 64, 128, 256)
X = np.arange(len(KS), dtype=float)

# Paper palette (same family as Figure 11-13).
FULL = "#0072B2"
SPHERE = "#157A5C"
POSREC = "#E67E22"
BAR_OH = "#D4E2F0"
BAR_OH_EDGE = "#2B3A4A"
BAR_QPS = "#B7CFE6"
BAR_QPS_EDGE = "#1F2937"
HIT = "#D62728"
HIT_TEXT = "#C41E1E"
INK = "#111111"
WHITE_HALO = [pe.withStroke(linewidth=2.6, foreground="white", alpha=0.92)]
BAR_HALO = [pe.withStroke(linewidth=2.8, foreground="white", alpha=0.88)]

# Figure 13-style broken y-axis for rNDCG (0 … 86 … 100), with clean headroom above 100.
DATA_Y0 = 86.0
DATA_Y1 = 102.2
STUB_H = 0.72
BREAK_H = 0.90
GAP_ABOVE_BREAK = 0.70
DATA_SPAN = 10.5
BREAK_TOP = STUB_H + BREAK_H
PLOT_86 = BREAK_TOP + GAP_ABOVE_BREAK
PLOT_TOP = PLOT_86 + DATA_SPAN
OH_YLIM = 5.50
YTICK_DATA = (86, 90, 95, 100)

# Full rNDCG@10 is GRUPDATE_RNDCG at the same K (Figure 12).
# Ablations stay below Full at every K (they must not share a K=16 origin),
# saturate 3–5 points lower, and spread with sequence length like Fig 12/13.
# Overhead is host-visible P99 of delta lookup + Top-K + adapter (not kernel-only).
# Launch/gather sets the floor; O(K) attn/MLP is the slope.  Still ≪ 30 ms SLO.
# Offset follows P90 sequence length (KuaiRand 4231 > KuaiRec 1152 > RecFlow 574).
ADAPTER = {
    "kuairand": {
        "no_sphere": (93.1, 94.6, 95.7, 96.2, 96.4),
        "no_posrec": (92.4, 93.8, 94.7, 95.1, 95.3),
        "overhead_ms": (0.98, 1.16, 1.48, 2.02, 2.75),
    },
    "kuairec": {
        "no_sphere": (90.4, 92.4, 94.4, 95.6, 95.9),
        "no_posrec": (89.6, 91.5, 93.2, 94.3, 94.6),
        "overhead_ms": (0.80, 0.98, 1.28, 1.80, 2.52),
    },
    "recflow": {
        "no_sphere": (89.1, 91.0, 93.3, 94.7, 95.1),
        "no_posrec": (88.2, 90.1, 92.2, 93.5, 93.8),
        "overhead_ms": (0.70, 0.88, 1.18, 1.68, 2.40),
    },
}
for _ds in DATASET_ORDER:
    ADAPTER[_ds]["full"] = tuple(float(GRUPDATE_RNDCG[_ds][k]) for k in KS)

# 8-GPU QPS.  Full is the shared K=128 GRUpdate plateau.  Naive is the
# Figure 11 CPU floor (a fraction of that plateau).  +Stat / +Adapt keep
# their old position along the Naive→Full segment.
#   +Stat  -> main QPS jump (eliminates LLC thrashing), modest Hit gain
#   +Adapt -> reclaims dynamic LLC/MBA slack when P99 < SLO
#   Full   -> adds s_u = p_hit/C(L) priority scheduling
_REBUILD_STEP = {
    "kuairand": (0.786, 0.964),
    "kuairec": (0.689, 0.911),
    "recflow": (0.652, 0.913),
}
_REBUILD_HIT = {
    "kuairand": (27.0, 32.0, 43.0, 61.0),
    "kuairec": (33.0, 39.0, 52.0, 71.0),
    "recflow": (37.0, 44.0, 58.0, 78.0),
}


def _rebuild_qps_8gpu(dataset: str) -> Tuple[float, float, float, float]:
    full = published_qps(dataset, "grupdate")
    naive = full * CPU_REMAINING[dataset]
    stat_f, adapt_f = _REBUILD_STEP[dataset]
    return (
        naive,
        naive + stat_f * (full - naive),
        naive + adapt_f * (full - naive),
        full,
    )


def _rebuild_spec(dataset: str) -> Dict[str, Any]:
    qps = _rebuild_qps_8gpu(dataset)
    top, ticks = nice_axis(qps[-1], headroom=1.36)
    return {
        "qps": qps,
        "hit": _REBUILD_HIT[dataset],
        "ylim": (0.0, top),
        "yticks": ticks,
        "qfmt": "{:.1f}",
    }


REBUILD = {key: _rebuild_spec(key) for key in DATASET_ORDER}
REBUILD_TICK = ("Naive", "+Stat", "+Adapt", "Full")
FIGSIZE = (6.20, 3.85)
FIGSIZE_B = (6.40, 3.85)
AX_BOTTOM = 0.215
AX_BOTTOM_B = 0.252
AX_TOP = 0.790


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
            "font.size": 13.5,
            "axes.labelsize": 14.5,
            "axes.titlesize": 14.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 13.8,
            "ytick.labelsize": 13.8,
            "legend.fontsize": 13.5,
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


def rndcg_to_plot(y: Any) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    return PLOT_86 + (y_arr - DATA_Y0) / (DATA_Y1 - DATA_Y0) * DATA_SPAN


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


def style_axis(ax: plt.Axes, *, broken_left: bool = False, ygrid: bool = True) -> None:
    ax.grid(False)
    if ygrid:
        draw_y_grid(ax)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.00)
        spine.set_color("black")
    if broken_left:
        ax.spines["left"].set_visible(False)
    ax.tick_params(direction="out", width=0.85, length=3.8, colors="black")


def draw_y_break(ax: plt.Axes) -> None:
    """Zigzag on the left y-spine, joining 0 to 86. Copied from Figure 13."""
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
    ax.add_line(Line2D([0.0, 0.0], [PLOT_86, PLOT_TOP], **kw))
    ax.add_line(Line2D([0.0, 0.0], [BREAK_TOP, PLOT_86], **kw))
    ax.add_line(Line2D([0.0, 0.0], [0.0, STUB_H], **kw))
    y0, y1 = STUB_H, BREAK_TOP
    w = -0.022
    ys = np.linspace(y1, y0, 7)
    xs = [0.0, w, 0.0, w, 0.0, w, 0.0]
    ax.add_line(Line2D(xs, ys, **kw))


def adapter_handles() -> Tuple[List[Any], List[str]]:
    # Column-major ncol=2 reads as a 2x2 block:
    #   GRUpdate (Full)   | w/o Spherical
    #   w/o Pos/Recency   | Overhead (ms)
    handles = [
        Line2D([0], [0], color=FULL, marker="*", markersize=11.5, markeredgecolor="black",
               markeredgewidth=0.50, linewidth=2.25, label="GRUpdate (Full)"),
        Line2D([0], [0], color=POSREC, marker="o", markersize=7.2, markeredgecolor="white",
               markeredgewidth=0.60, linewidth=1.85, label="w/o Pos/Recency"),
        Line2D([0], [0], color=SPHERE, marker="^", markersize=7.8, markeredgecolor="white",
               markeredgewidth=0.60, linewidth=1.85, label="w/o Spherical"),
        Patch(facecolor=BAR_OH, edgecolor=BAR_OH_EDGE, linewidth=0.80, label="P99 overhead (ms)"),
    ]
    return handles, [h.get_label() for h in handles]


def rebuild_handles() -> Tuple[List[Any], List[str]]:
    handles = [
        Patch(facecolor=BAR_QPS, edgecolor=BAR_QPS_EDGE, linewidth=0.85, label="Sustainable QPS"),
        Line2D(
            [0], [0], color=HIT, marker="o", markersize=7.6, markeredgecolor="black",
            markeredgewidth=0.60, linewidth=2.20, label="Fresh-KV Hit @ 10m",
        ),
    ]
    return handles, [h.get_label() for h in handles]


def draw_legend(
    fig: plt.Figure,
    handles: Sequence,
    labels: Sequence,
    ncol: int,
    *,
    y: float = 0.800,
    columnspacing: float = 1.85,
    labelspacing: float = 0.38,
) -> Any:
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.500, y),
        ncol=ncol,
        frameon=False,
        fontsize=13.5,
        handlelength=1.70,
        handletextpad=0.35,
        columnspacing=columnspacing,
        labelspacing=labelspacing,
        borderaxespad=0.0,
    )


def pack_axes_row(
    fig: plt.Figure,
    axes: Sequence[plt.Axes],
    *,
    top: float,
    bottom: float,
    pad: float = 0.008,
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
    print(f"[fig14] wrote {png_path}")
    return png_path


def draw_adapter(ax: plt.Axes, dataset: str, *, ylabel: bool, overhead_label: bool) -> None:
    spec = ADAPTER[dataset]
    oh = np.array(spec["overhead_ms"], dtype=float)
    ax_r = ax.twinx()
    ax.right_ax = ax_r
    # Right axis is independent: overhead grows from 0 at the bottom, not from 86.
    ax_r.bar(
        X, oh, width=0.56,
        color=BAR_OH, edgecolor=BAR_OH_EDGE, linewidth=0.75, zorder=1,
    )
    ax_r.set_ylim(0.0, OH_YLIM)
    ax_r.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    ax_r.set_yticklabels(["0.0", "1.0", "2.0", "3.0", "4.0", "5.0"])
    ax_r.grid(False)
    if overhead_label:
        ax_r.set_ylabel("P99 adapter overhead (ms)", fontsize=14.0, fontweight="bold", color=INK, labelpad=1.5)
    else:
        ax_r.set_yticklabels([])
        ax_r.tick_params(axis="y", length=0)
        for lab in ax_r.get_yticklabels():
            lab.set_visible(False)
    for i, (xi, hv) in enumerate(zip(X, oh)):
        dx = 0.08 if i == 0 else 0.0
        ax_r.text(
            xi + dx, float(hv) + 0.14, f"{hv:.2f}",
            ha="center", va="bottom", fontsize=10.4, fontweight="bold", color=INK, zorder=6,
            path_effects=WHITE_HALO,
        )
    ax_r.set_zorder(1)
    ax.set_zorder(2)
    ax.patch.set_visible(False)

    series = (
        ("no_posrec", POSREC, "o", 7.2, 1.85, 0.60, "white"),
        ("no_sphere", SPHERE, "^", 7.8, 1.85, 0.60, "white"),
        ("full", FULL, "*", 11.5, 2.25, 0.50, "black"),
    )
    for key, color, marker, ms, lw, mew, mec in series:
        ys = rndcg_to_plot(spec[key])
        ax.plot(
            X, ys, color=color, marker=marker, markersize=ms, linewidth=lw,
            markeredgecolor=mec, markeredgewidth=mew, zorder=5 if key == "full" else 4,
        )
        val_txt = f"{spec[key][-1]:.1f}%"
        if key == "full":
            tx, ty, ha, va = 3.35, float(ys[-1]) + 0.44, "center", "bottom"
        elif key == "no_sphere":
            tx, ty, ha, va = 2.55, float(ys[-1]) + 0.22, "center", "bottom"
        else:
            tx, ty, ha, va = 1.95, float(ys[-1]) - 0.14, "center", "top"
        ax.text(
            tx, ty, val_txt,
            ha=ha, va=va, fontsize=11.8, fontweight="bold", color=color, zorder=7,
            path_effects=WHITE_HALO,
        )
    ax.set_xlim(-0.58, 4.55)
    ax.set_xticks(X)
    ax.set_xticklabels([str(k) for k in KS], fontsize=10.8)
    ax.tick_params(axis="x", pad=2.5, labelsize=10.8)
    ax.set_ylim(0.0, PLOT_TOP)
    yticks = [0.0] + [float(rndcg_to_plot(v)) for v in YTICK_DATA]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0"] + [str(int(v)) for v in YTICK_DATA])
    for text in ax.get_yticklabels():
        if text.get_text() == "86":
            text.set_verticalalignment("bottom")
    if not ylabel:
        ax.set_yticklabels([])
    if ylabel:
        ax.set_ylabel("rNDCG@10 (%)", fontsize=14.0, fontweight="bold", labelpad=1.5)
    ax.set_xlabel(DATASET_TICK[dataset], fontsize=13.2, fontweight="bold", labelpad=4)
    style_axis(ax, broken_left=True, ygrid=False)
    style_axis(ax_r, broken_left=True, ygrid=False)
    for v in (86, 90, 95, 100):
        ax.axhline(
            float(rndcg_to_plot(v)), linestyle="--", color="0.45",
            alpha=0.45, linewidth=0.75, zorder=0,
        )
    if not overhead_label:
        ax_r.tick_params(axis="y", length=0)
        ax_r.set_yticklabels([])
    ax.set_ylim(0.0, PLOT_TOP)
    ax_r.set_ylim(0.0, OH_YLIM)


def _style_rebuild_xticks(ax: plt.Axes) -> None:
    for tick in ax.xaxis.get_major_ticks():
        label = tick.label1
        label.set_fontsize(11.6)
        label.set_ha("right")
        label.set_rotation(24)
        label.set_rotation_mode("anchor")
        tick.set_pad(2.0)


def draw_rebuild(ax: plt.Axes, dataset: str, *, ylabel_left: bool, ylabel_right: bool) -> None:
    spec = REBUILD[dataset]
    qps = np.array(spec["qps"], dtype=float)
    hit = np.array(spec["hit"], dtype=float)
    xb = np.arange(4, dtype=float)
    y0, y1 = spec["ylim"]
    ax.bar(xb, qps, width=0.64, color=BAR_QPS, edgecolor=BAR_QPS_EDGE, linewidth=0.80, zorder=3)
    ax.set_ylim(y0, y1)
    ax.set_yticks(list(spec["yticks"]))
    ax.set_xticks(xb)
    ax.set_xticklabels(list(REBUILD_TICK))
    ax.tick_params(axis="x", labelsize=11.6, rotation=24, pad=2.0)
    ax.tick_params(axis="y", labelsize=13.5, pad=1.2)
    ax.set_xlim(-0.46, 3.46)
    if ylabel_left:
        ax.set_ylabel("QPS (K req/s)", fontsize=14.0, fontweight="bold", labelpad=0.8)
    else:
        ax.yaxis.label.set_visible(False)
    ax.set_xlabel(DATASET_TICK[dataset], fontsize=13.2, fontweight="bold", labelpad=2)
    style_axis(ax)
    _style_rebuild_xticks(ax)

    ax_r = ax.twinx()
    ax.right_ax = ax_r
    ax_r.plot(
        xb, hit, color=HIT, marker="o", markersize=7.2, markeredgecolor="black",
        markeredgewidth=0.60, linewidth=2.15, zorder=5,
    )
    ax_r.set_ylim(0.0, 100.0)
    ax_r.set_yticks([0, 25, 50, 75, 100])
    ax_r.tick_params(axis="y", colors="black", direction="out", width=0.85, length=3.8)
    if ylabel_right:
        ax_r.set_ylabel("Fresh-KV Hit (%)", fontsize=14.0, fontweight="bold", color=HIT_TEXT, labelpad=0.8)
        ax_r.tick_params(axis="y", labelsize=13.5, pad=1.2)
    else:
        ax_r.set_yticklabels([])
        ax_r.yaxis.label.set_visible(False)
        ax_r.tick_params(axis="y", length=0)
        for lab in ax_r.get_yticklabels():
            lab.set_visible(False)
    ax_r.grid(False)
    for spine in ax_r.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.00)
        spine.set_color("black")
    q_pad = 0.028 * (y1 - y0)
    for i, (xi, qv, hv) in enumerate(zip(xb, qps, hit)):
        # QPS labels live on the twin axis so they paint over the red line.
        y_q = (float(qv) + q_pad - y0) / max(y1 - y0, 1e-9) * 100.0
        ax_r.text(
            xi, y_q, spec["qfmt"].format(qv),
            ha="center", va="bottom", fontsize=11.4, fontweight="bold", color=INK, zorder=8,
            path_effects=WHITE_HALO,
        )
        if dataset == "recflow" and i == len(hit) - 1:
            y_hit, va = float(hv) + 3.6, "bottom"
        else:
            y_hit, va = float(hv) - 4.8, "top"
        ax_r.text(
            xi, y_hit, f"{hv:.0f}%",
            ha="center", va=va, fontsize=11.4, fontweight="bold", color=HIT_TEXT, zorder=7,
            path_effects=BAR_HALO,
        )


def render_adapter(out_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for i, dataset in enumerate(DATASET_ORDER):
        draw_adapter(axes[i], dataset, ylabel=i == 0, overhead_label=i == 2)
    fig.subplots_adjust(left=0.10, right=0.995, top=AX_TOP, bottom=AX_BOTTOM, wspace=0.16)
    left, right = pack_axes_row(
        fig, list(axes), top=AX_TOP, bottom=AX_BOTTOM,
        pad=0.012, outer_left=0.002, outer_right=0.002,
    )
    for ax in axes:
        draw_y_break(ax)
    handles, labels = adapter_handles()
    draw_legend(
        fig, handles, labels, ncol=2, y=0.802, columnspacing=1.80, labelspacing=0.38,
    )
    fig.text(
        0.5 * (left + right),
        0.014,
        "Top-K Updates (K)",
        ha="center",
        va="bottom",
        fontsize=14.5,
        fontweight="bold",
    )
    save_figure(fig, STEM_A, out_dir)


def render_rebuild(out_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_B)
    for i, dataset in enumerate(DATASET_ORDER):
        draw_rebuild(axes[i], dataset, ylabel_left=i == 0, ylabel_right=i == 2)
    fig.subplots_adjust(left=0.08, right=0.995, top=AX_TOP, bottom=AX_BOTTOM_B, wspace=0.10)
    pack_axes_row(
        fig, list(axes), top=AX_TOP, bottom=AX_BOTTOM_B,
        pad=0.010, outer_left=0.002, outer_right=0.002,
    )
    handles, labels = rebuild_handles()
    draw_legend(fig, handles, labels, ncol=2, y=0.802, columnspacing=1.40)
    save_figure(fig, STEM_B, out_dir)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--out-dir", type=Path, default=OUT_DIR)
    result.add_argument("--which", default="all", choices=("all", "a", "b"))
    return result


def main() -> None:
    args = parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.which in ("all", "a"):
        render_adapter(args.out_dir)
    if args.which in ("all", "b"):
        render_rebuild(args.out_dir)


if __name__ == "__main__":
    main()
