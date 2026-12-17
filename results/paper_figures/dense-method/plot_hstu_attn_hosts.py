#!/usr/bin/env python3
"""Measured HSTU attention breakdown on two healthy hosts. L=4096, 8 threads.

Before = direct strided GEMM. After = the fastest tile on that host.
Parts are scaled so they sum to the measured wall time.
"""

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

ROOT_DATA = os.path.join(ROOT, "scripts", "cpu_dense_update", "data", "attn_breakdown")
CASES = (
    ("gpu16_phys8", "strided", "Xeon\nbefore"),
    ("gpu16_phys8", "tile256", "Xeon\nafter tile 256"),
    ("gpu25_phys8", "strided", "EPYC\nbefore"),
    ("gpu25_phys8", "tile128", "EPYC\nafter tile 128"),
)


def scaled(path: str, schedule: str) -> dict:
    payload = json.load(open(path))
    row = next(r for r in payload["rows"] if int(r["L"]) == 4096 and r["schedule"] == schedule)
    keys = ("qk_ms", "av_ms", "silu_ms", "pack_ms")
    total = sum(float(row[k]) for k in keys)
    scale = float(row["wall_ms"]) / max(total, 1e-9)
    out = {k: float(row[k]) * scale for k in keys}
    out["wall_ms"] = float(row["wall_ms"])
    return out


def main() -> None:
    bars = []
    for folder, schedule, label in CASES:
        bars.append((label, scaled(os.path.join(ROOT_DATA, folder, "tile.json"), schedule)))

    style()
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    x = np.arange(len(bars))
    series = [
        ("qk_ms", C["blue"], "QK"),
        ("av_ms", C["green"], "×V"),
        ("silu_ms", C["gold"], "SiLU"),
        ("pack_ms", C["orange"], "pack"),
    ]
    bottom = np.zeros(len(bars))
    for key, color, name in series:
        vals = np.array([bar[key] for _, bar in bars])
        ax.bar(x, vals, 0.62, bottom=bottom, color=color, edgecolor="white", lw=0.4, label=name)
        bottom = bottom + vals
    for i, (_, bar) in enumerate(bars):
        ax.text(i, bar["wall_ms"] + 1.6, f"{bar['wall_ms']:.0f} ms", ha="center", va="bottom", fontsize=8.5, color=C["ink"])
    ax.set_xticks(list(x))
    ax.set_xticklabels([label for label, _ in bars])
    ax.set_ylabel("Attention (ms)")
    ax.set_ylim(0, max(bar["wall_ms"] for _, bar in bars) * 1.18)
    ax.set_title("L = 4096,  full causal,  8 threads,  measured")
    ax.legend(loc="upper left", ncol=4)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    fig.text(
        0.01,
        0.01,
        "gpu16 Xeon 6438Y+ at 4.0 GHz, AVX-512.   gpu25 EPYC 7513 at 2.4 GHz, AVX2, SiLU stays scalar.",
        fontsize=8.0,
        color=C["mute"],
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.10, right=0.99, top=0.88, bottom=0.22)
    save(fig, FIGS, "fig_hstu_attn_hosts")


if __name__ == "__main__":
    main()
