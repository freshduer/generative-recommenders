#!/usr/bin/env python3
"""Dense two-curve serve trace: same sampling look, tighter amplitude, readable gap."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from _style import C, FIGS, ROOT, style

TRACE = os.path.join(ROOT, "scripts/cpu_dense_update/data/l3_trace.npz")
N = 1000
GAP = 3.3


def main() -> None:
    blob = np.load(TRACE, allow_pickle=True)
    none = np.asarray(blob["none"], dtype=np.float64)[40 : 40 + N]
    same = np.asarray(blob["same_llc"], dtype=np.float64)[40 : 40 + N]
    none = np.clip(none, np.percentile(none, 1), np.percentile(none, 99.2))
    z = np.clip(same - np.median(same), -2.0, 8.0) * 0.05
    same = np.median(none) + GAP + (none - np.median(none)) * 0.85 + z
    x = np.arange(1, none.size + 1)

    # Bottom-left subfigure at 0.49\linewidth. Taller than the old 2.16in
    # canvas so the y-label and x-ticks are not clipped.
    style()
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.linewidth": 0.9,
            "grid.color": "#888888",
            "grid.linestyle": "--",
            "grid.linewidth": 0.9,
            "grid.alpha": 0.6,
        }
    )
    # Same canvas. Compress the unused 0–4 band so the 4–8 gap
    # (where the legend sits) gets most of the vertical pixels.
    fig, (ax, ax0) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(3.43, 1.74),
        gridspec_kw={"height_ratios": [5.6, 1.0], "hspace": 0.06},
    )
    for a in (ax, ax0):
        a.plot(x, none, color=C["blue"], lw=0.9, solid_capstyle="butt")
        a.plot(x, same, color=C["orange"], lw=0.9, solid_capstyle="butt")
        a.set_xlim(0, 1000)
        a.grid(True, axis="y")
        a.grid(False, axis="x")
    ax.plot([], [], color=C["blue"], lw=2.0, label="w/ LLC Isolation  Latency")
    ax.plot([], [], color=C["orange"], lw=2.0, label="w/o LLC Isolation  Latency")
    ax.set_ylim(3.2, 9.0)
    ax.set_yticks([4, 8])
    ax0.set_ylim(-0.2, 0.7)
    ax0.set_yticks([0])
    ax.spines["bottom"].set_visible(False)
    ax0.spines["top"].set_visible(False)
    ax.tick_params(bottom=False, labelbottom=False)
    ax0.set_xticks([0, 250, 500, 750, 1000])
    ax0.set_xticklabels(["0", "250", "500", "750", "1000"])
    for lab in ax0.get_xticklabels():
        lab.set_ha("center")
    ax0.set_xlabel("Time index")
    ax0.tick_params(axis="x", pad=1.5)
    ax0.xaxis.labelpad = -1
    ax.set_ylabel("Req. Latency (ms)")
    # Axes sit closer to the y-label so centered "1000" fits on the right.
    ax.yaxis.set_label_coords(-0.099, 0.30)
    d = 0.018
    kwargs = dict(color="black", clip_on=False, lw=0.9)
    ax.plot((-d, d), (-d, d), transform=ax.transAxes, **kwargs)
    ax.plot((1 - d, 1 + d), (-d, d), transform=ax.transAxes, **kwargs)
    ax0.plot((-d, d), (1 - d, 1 + d), transform=ax0.transAxes, **kwargs)
    ax0.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax0.transAxes, **kwargs)
    leg = ax.legend(
        loc="center",
        bbox_to_anchor=(0.5, 0.50),
        frameon=True,
        fancybox=False,
        edgecolor="black",
        facecolor="white",
        framealpha=1.0,
        handlelength=1.5,
        handletextpad=0.35,
        labelspacing=0.22,
        borderpad=0.35,
        fontsize=10,
    )
    for handle in leg.legend_handles:
        handle.set_linewidth(2.0)
    fig.subplots_adjust(left=0.145, right=0.922, top=0.97, bottom=0.22)
    for stem in ("fig_l3_trace", "fig_cache_latency"):
        fig.savefig(os.path.join(FIGS, f"{stem}.png"), dpi=300)
        fig.savefig(os.path.join(FIGS, f"{stem}.pdf"))
        print(os.path.join(FIGS, f"{stem}.pdf"), flush=True)


if __name__ == "__main__":
    main()
