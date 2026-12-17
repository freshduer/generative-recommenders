#!/usr/bin/env python3
"""One schematic: SiLU scores do not renormalize, so HSTU can skip tiles."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

from _style import C, FIGS, save, style


def softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    s = sum(ex)
    return [v / s for v in ex]


def silu(x):
    return x / (1.0 + math.exp(-x))


def mini_bars(ax, values, colors, title, note, note_color):
    xs = range(len(values))
    ax.bar(xs, values, 0.62, color=colors, edgecolor="white", lw=0.4, zorder=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["k1", "k2", "k3"])
    ax.set_ylim(0, 0.88)
    ax.set_yticks([0, 0.4, 0.8])
    ax.set_title(title, loc="left", fontsize=9.4, pad=3)
    for i, v in enumerate(values):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color=C["ink"])
    ax.text(0.98, 0.92, note, transform=ax.transAxes, ha="right", va="top", fontsize=8.0, color=note_color)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")


def tile(ax, x, y, w, h, fc, label, tc, ls="-"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fc,
            edgecolor=C["ink"],
            linewidth=0.9,
            linestyle=ls,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.4, color=tc)


def panel_tiles(ax):
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.35)
    ax.axis("off")
    ax.grid(False)

    labels = ["old", "old", "old", "recent", "recent"]
    xs = [1.70, 3.20, 4.70, 6.20, 7.70]
    w, h = 1.32, 0.78

    ax.text(0.08, 2.55, "softmax", ha="left", va="center", fontsize=9.0, color=C["red"])
    ax.text(0.08, 2.30, "LLM", ha="left", va="center", fontsize=8.0, color=C["mute"])
    for x, lab in zip(xs, labels):
        tile(ax, x, 2.15, w, h, "#F4E8E8" if lab == "old" else "#E7F0F8", "compute", C["red"] if lab == "old" else C["blue"])

    ax.text(0.08, 1.22, "SiLU", ha="left", va="center", fontsize=9.0, color=C["green"])
    ax.text(0.08, 0.97, "HSTU", ha="left", va="center", fontsize=8.0, color=C["mute"])
    for x, lab in zip(xs, labels):
        if lab == "old":
            tile(ax, x, 0.82, w, h, "#EEF1F4", "skip", C["mute"], ls="--")
        else:
            tile(ax, x, 0.82, w, h, "#E7F3EC", "compute", C["green"])

    ax.plot([xs[0], xs[2] + w], [0.48, 0.48], color=C["mute"], lw=0.9)
    ax.text((xs[0] + xs[2] + w) / 2, 0.28, "outside the window", ha="center", va="center", fontsize=8.2, color=C["mute"])
    ax.plot([xs[3], xs[4] + w], [0.48, 0.48], color=C["green"], lw=0.9)
    ax.text((xs[3] + xs[4] + w) / 2, 0.28, "keep", ha="center", va="center", fontsize=8.2, color=C["green"])
    ax.set_title("(b)  Old tiles can be dropped; remaining scores stay valid", loc="left", pad=6)


def main() -> None:
    style()
    scores = [2.0, 1.0, 0.0]
    sm_all = softmax(scores)
    sm_drop = softmax(scores[:2]) + [0.0]
    scale = 3.0
    sl_all = [silu(x) / scale for x in scores]
    sl_drop = [silu(x) / scale for x in scores[:2]] + [0.0]
    live = [C["blue"], C["blue"], C["gold"]]
    dead = [C["blue"], C["blue"], "#C5CBD2"]

    fig = plt.figure(figsize=(11.3, 4.15))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.55], wspace=0.38, hspace=0.55)
    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])
    axb = fig.add_subplot(gs[:, 2])

    mini_bars(ax00, sm_all, live, "softmax · all 3 keys", "sum = 1", C["mute"])
    mini_bars(ax01, sm_drop, dead, "softmax · drop k3", "k1, k2 change", C["red"])
    mini_bars(ax10, sl_all, live, "SiLU / N · all 3 keys", "independent", C["mute"])
    mini_bars(ax11, sl_drop, dead, "SiLU / N · drop k3", "k1, k2 same", C["green"])
    ax00.set_ylabel("weight")
    ax10.set_ylabel("weight")
    panel_tiles(axb)

    fig.text(0.01, 0.98, "(a)  Dropping a key rewrites softmax; SiLU is unchanged", fontsize=11.5, va="top")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.10)
    save(fig, FIGS, "fig_hstu_silu_skip")


if __name__ == "__main__":
    main()
