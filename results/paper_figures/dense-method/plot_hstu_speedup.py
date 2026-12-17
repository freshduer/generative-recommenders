#!/usr/bin/env python3
"""Before/after: dense (LLM-style tiles) vs skip (HSTU tile skip)."""

from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _style import C, FIGS, ROOT, save, style

BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update", "hstu_schedule_bench.json")
BR = 64
BC = 64


def n_tiles(length: int, window: int) -> tuple[int, int]:
    n_q = (length + BR - 1) // BR
    dense = 0
    skip = 0
    for qi in range(n_q):
        i0 = qi * BR
        br = min(BR, length - i0)
        k_hi = i0 + br
        dense += (k_hi + BC - 1) // BC
        k_lo = 0 if window <= 0 else max(0, i0 - window)
        skip += (max(k_hi - k_lo, 0) + BC - 1) // BC
    return dense, skip


def main() -> None:
    payload = json.load(open(BENCH))
    rows = [r for r in payload["rows"] if int(r["length"]) >= 1024]
    style()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35), gridspec_kw={"width_ratios": [1.35, 1.0]})

    labels = []
    before = []
    after = []
    speedup = []
    tile_ratio = []
    for row in rows:
        length = int(row["length"])
        window = int(row["window"])
        if window <= 0:
            continue
        labels.append(f"{length // 1024}k/{window}")
        before.append(float(row["dense_ms"]))
        after.append(float(row["skip_ms"]))
        speedup.append(float(row["dense_ms"]) / float(row["skip_ms"]))
        d_n, s_n = n_tiles(length, window)
        tile_ratio.append(d_n / s_n)

    x = np.arange(len(labels))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, before, w, color=C["gray"], edgecolor="white", lw=0.4, label="Before  dense")
    ax.bar(x + w / 2, after, w, color=C["green"], edgecolor="white", lw=0.4, label="After  skip")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlabel("L / W")
    ax.set_ylabel("Attention (ms)")
    ax.set_title("Same math, fewer tiles")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.set_ylim(0, max(before) * 1.12)

    ax = axes[1]
    ax.bar(x - w / 2, tile_ratio, w, color="#C5CBD2", edgecolor="white", lw=0.4, label="Tiles saved")
    ax.bar(x + w / 2, speedup, w, color=C["green"], edgecolor="white", lw=0.4, label="Measured")
    for i, (s, t) in enumerate(zip(speedup, tile_ratio)):
        ax.text(i, max(s, t) + 0.15, f"{s:.1f}×", ha="center", va="bottom", fontsize=8.0, color=C["green"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlabel("L / W")
    ax.set_ylabel("Speedup")
    ax.set_title("Win tracks L² → LW")
    ax.axhline(1.0, color=C["mute"], lw=0.8, ls="--")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.set_ylim(0, max(speedup + tile_ratio) * 1.18)

    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.16, wspace=0.28)
    save(fig, FIGS, "fig_hstu_skip_speedup")
    print("pairs", list(zip(labels, [round(s, 2) for s in speedup], [round(t, 2) for t in tile_ratio])))


if __name__ == "__main__":
    main()
