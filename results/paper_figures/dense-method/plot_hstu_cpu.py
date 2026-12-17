#!/usr/bin/env python3
"""Breakdown of CPU HSTU attention at full causal length. Not a window-skip chart."""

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

BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update", "hstu_cpu_tile_bench.json")
ORDER = ["strided", "tile64", "tile128", "tile256"]
LABEL = {
    "strided": "direct\nstride",
    "tile64": "tile 64\nGPU size",
    "tile128": "tile 128",
    "tile256": "tile 256\nL2",
}


def main() -> None:
    payload = json.load(open(BENCH))
    rows = [r for r in payload["rows"] if int(r["L"]) == 4096 and r["schedule"] in ORDER]
    rows = sorted(rows, key=lambda r: ORDER.index(r["schedule"]))
    style()
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    x = np.arange(len(rows))
    pack, qk, silu, av = [], [], [], []
    walls = []
    for row in rows:
        p = float(row["pack_ms"])
        q = float(row["qk_ms"])
        s = float(row["silu_ms"])
        a = float(row["av_ms"])
        wall = float(row["wall_ms"])
        scale = wall / max(p + q + s + a, 1e-6)
        pack.append(p * scale)
        qk.append(q * scale)
        silu.append(s * scale)
        av.append(a * scale)
        walls.append(wall)

    b0 = np.zeros(len(rows))
    series = [
        (qk, C["blue"], "QK"),
        (av, C["green"], "× V"),
        (silu, C["gold"], "SiLU"),
        (pack, C["orange"], "pack"),
    ]
    for vals, color, name in series:
        ax.bar(x, vals, 0.62, bottom=b0, color=color, edgecolor="white", lw=0.4, label=name)
        b0 = b0 + np.array(vals)

    for i, wall in enumerate(walls):
        ax.text(i, wall + 4, f"{wall:.0f} ms", ha="center", va="bottom", fontsize=8.5, color=C["ink"])

    ax.set_xticks(list(x))
    ax.set_xticklabels([LABEL[r["schedule"]] for r in rows])
    ax.set_xlabel("L = 4096,  full causal,  same math")
    ax.set_ylabel("Attention (ms)")
    ax.set_ylim(0, max(walls) * 1.16)
    ax.set_title("Almost all CPU time is QK and ×V")
    ax.legend(loc="upper right", ncol=4)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.18)
    save(fig, FIGS, "fig_hstu_cpu_breakdown")


if __name__ == "__main__":
    main()
