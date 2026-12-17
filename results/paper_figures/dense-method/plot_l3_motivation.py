#!/usr/bin/env python3
"""Motivation: rebuild fights the serve L3, and only some CPUs can step aside.

gpu25 EPYC 7513, healthy. Same-CCD = leftover cores on the serve L3, not
the serve threads. Other-CCD = a different private L3 on the same socket.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from _style import C, FIGS, ROOT, save, style

SUMMARY = os.path.join(
    ROOT, "scripts/cpu_dense_update/data/gpu25_epyc7513/interference_summary.json"
)


def box(ax, x, y, w, h, fc, ec="#1F2328", lw=0.9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2,
        )
    )


def main() -> None:
    t = json.load(open(SUMMARY))
    same, other, shared = t["rb-same-ccd"], t["rb-other-ccd"], t["rb-shared"]

    style()
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), gridspec_kw={"width_ratios": [1.0, 1.05, 1.2]})

    # --- (a) controlled L3 test: not sharing cores ---
    ax = axes[0]
    labs = ["Same L3\n(other cores)", "Other L3\n(other CCD)"]
    gather = [same["d_cpu_gather_p99"], other["d_cpu_gather_p99"]]
    e2e = [same["d_e2e_p99"], other["d_e2e_p99"]]
    rate = [same["rebuild_users_per_s"], other["rebuild_users_per_s"]]
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, gather, w, color=C["gold"], edgecolor="white", lw=0.4, label="Δ gather P99")
    ax.bar(x + w / 2, e2e, w, color=C["red"], edgecolor="white", lw=0.4, label="Δ e2e P99")
    ax.axhline(0, color=C["mute"], lw=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labs)
    ax.set_ylabel("Δ vs no-rebuild (ms)")
    ax.set_ylim(-0.08, 0.40)
    ax.set_title("L3 sharing, cores not shared")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    for i, (g, e, r) in enumerate(zip(gather, e2e, rate)):
        ax.text(i - w / 2, max(g, 0) + 0.012, f"{g:.2f}", ha="center", va="bottom", fontsize=8.0, color=C["gold"])
        ax.text(i + w / 2, max(e, 0) + 0.012, f"{e:.2f}", ha="center", va="bottom", fontsize=8.0, color=C["red"])
    ax.text(0, -0.072, "rebuild 7.6 u/s", ha="center", va="bottom", fontsize=7.4, color=C["green"])
    ax.text(1, -0.072, "rebuild 23.9 u/s", ha="center", va="bottom", fontsize=7.4, color=C["green"])

    # --- (b) which stage moves ---
    ax = axes[1]
    places = [
        ("Same L3", same),
        ("Other L3", other),
        ("Shared cores", shared),
    ]
    stages = [
        ("d_cpu_gather_p99", "gather", C["gold"]),
        ("d_xfer_p99", "H2D", C["blue"]),
        ("d_gpu_p99", "GPU", C["gray"]),
    ]
    x = np.arange(len(places))
    w = 0.24
    for j, (key, name, color) in enumerate(stages):
        vals = [p[key] for _, p in places]
        ax.bar(x + (j - 1) * w, vals, w, color=color, edgecolor="white", lw=0.4, label=name)
    ax.axhline(0, color=C["mute"], lw=0.7)
    ax.set_xticks(list(x))
    ax.set_xticklabels([n for n, _ in places])
    ax.set_ylabel("Δ P99 (ms)")
    ax.set_ylim(-0.15, 1.65)
    ax.set_title("Only host gather moves")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.text(2, 1.50, f"shared cores\ngather +{shared['d_cpu_gather_p99']:.2f} ms", ha="center", va="top", fontsize=7.2, color=C["gold"])

    # --- (c) playbook ---
    ax = axes[2]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.set_title("Isolation that actually exists")

    ax.text(0.2, 11.35, "EPYC  ·  one private L3 per CCD", fontsize=8.3, color=C["ink"], fontweight="bold")
    for i, fc in enumerate(("#D7E6F4", "#F3E6C8", "#F3E6C8", "#F3E6C8")):
        box(ax, 0.25 + i * 2.9, 8.85, 2.7, 1.85, fc)
        ax.text(1.6 + i * 2.9, 9.95, f"CCD {i}", ha="center", fontsize=7.6)
        ax.text(1.6 + i * 2.9, 9.35, "serve" if i == 0 else "rebuild", ha="center", fontsize=7.0, color=C["mute"])
    ax.text(0.25, 8.35, "Action: pin rebuild to another CCD.   Measured ΔP99 +0.03 ms.", fontsize=7.3, color=C["green"])

    ax.text(0.2, 7.45, "Dual Xeon  ·  one LLC per socket", fontsize=8.3, color=C["ink"], fontweight="bold")
    box(ax, 0.25, 5.15, 5.5, 1.7, "#D7E6F4")
    box(ax, 6.15, 5.15, 5.5, 1.7, "#F3E6C8")
    ax.text(3.0, 6.15, "socket 0   serve", ha="center", fontsize=7.7)
    ax.text(8.9, 6.15, "socket 1   rebuild", ha="center", fontsize=7.7)
    ax.text(0.25, 4.65, "Action: other socket is the only other L3.   H2D becomes remote.", fontsize=7.3, color=C["gold"])

    ax.text(0.2, 3.75, "One Xeon socket  ·  one shared LLC", fontsize=8.3, color=C["ink"], fontweight="bold")
    box(ax, 0.25, 1.55, 11.4, 1.7, "#F4E8E8")
    ax.text(6.0, 2.55, "serve and rebuild stay in the same L3", ha="center", fontsize=7.7)
    ax.text(
        0.25,
        0.55,
        "No CCD to step into.  UVA takes gather off the CPU  (measured ΔP99 ≈ 0).\n"
        "CAT/MBA can cap rebuild ways and DRAM bandwidth; not measured on kernel 5.4.",
        fontsize=7.3,
        color=C["mute"],
        va="center",
    )

    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.18, wspace=0.32)
    save(fig, FIGS, "fig_l3_motivation")


if __name__ == "__main__":
    main()
