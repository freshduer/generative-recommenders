#!/usr/bin/env python3
"""Architecture sketch: leftover-core CPU Green-KV that does not touch serve."""

from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _style import C, FIGS, save, style


def box(ax, x, y, w, h, fc, title, body, tc=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            facecolor=fc,
            edgecolor=C["ink"],
            linewidth=1.0,
        )
    )
    ax.text(x + 0.03, y + h - 0.08, title, fontsize=10, fontweight="bold", color=tc or C["ink"], va="top")
    ax.text(x + 0.03, y + h - 0.22, body, fontsize=8.4, color=C["mute"], va="top", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=10,
            color=C["ink"],
            lw=1.1,
        )
    )


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.grid(False)
    ax.set_title("CPU Green-KV rebuild uses leftover host cores only", loc="left", pad=8)

    box(
        ax,
        0.2,
        2.5,
        3.2,
        2.0,
        "#EEF5F9",
        "GPU serve  (one CCD / L3)",
        "UVA gather from host table\nCUDA graph append + ranker\nserve cores + SMT never shared",
        C["blue"],
    )
    box(
        ax,
        3.7,
        2.5,
        3.2,
        2.0,
        "#FBF4EA",
        "CPU rebuild  (other CCDs)",
        "one process per 8 leftover cores\nQueue A GPU-resident, then B\nscore = E[req] × dQ / cpu_ms",
        C["gold"],
    )
    box(
        ax,
        7.2,
        2.5,
        3.2,
        2.0,
        "#EAF5EE",
        "Slotted Green H2D",
        "after serve H2D and graph.replay\nNT pack; copy stream not waited\nflip at iteration boundary",
        C["green"],
    )
    box(
        ax,
        0.2,
        0.25,
        5.0,
        1.9,
        "#F7F2FA",
        "Per-socket leftover + AIMD",
        "1 worker = 1 non-serve CCD (8t)\n1 serve CCD per GPU\n2× 9684X, 8 GPU: 16 workers/node",
        C["purple"],
    )
    box(
        ax,
        5.5,
        0.25,
        4.9,
        1.9,
        "#FAEEEE",
        "Do not",
        "no extra machines; no serve cores\nno SMT siblings; no same-CCD flood\nno dirty H2D; no fat OpenMP on one user",
        C["red"],
    )
    arrow(ax, 3.4, 3.5, 3.7, 3.5)
    arrow(ax, 6.9, 3.5, 7.2, 3.5)
    save(fig, FIGS, "fig_cpu_pipeline")


if __name__ == "__main__":
    main()
