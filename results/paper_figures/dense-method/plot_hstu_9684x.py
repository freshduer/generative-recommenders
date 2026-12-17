#!/usr/bin/env python3
"""Why the front of the attention bar is large, and when the tail shows.

Left bar is the measured L=4096 full-causal run (direct stride, 8 threads).
Right bar keeps that measured SiLU time and replaces QK and xV with the
same FLOPs at 60% of one EPYC 9684X CCD. The right bar is a model.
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

BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update", "hstu_cpu_tile_bench.json")
PEAK_FP32 = 8 * 32 * 2.55  # GFLOP/s, one 9684X CCD
FILL = 0.60


def attn_flops(length: int = 4096) -> float:
    heads, dim = 4, 128
    return heads * (dim + dim) * length * (length + 1)


def measured_parts() -> dict:
    payload = json.load(open(BENCH))
    row = next(r for r in payload["rows"] if int(r["L"]) == 4096 and r["schedule"] == "strided")
    keys = ("qk_ms", "av_ms", "silu_ms", "pack_ms")
    total = sum(float(row[k]) for k in keys)
    scale = float(row["wall_ms"]) / total
    parts = {k: float(row[k]) * scale for k in keys}
    parts["wall_ms"] = float(row["wall_ms"])
    return parts


def main() -> None:
    got = measured_parts()
    gemm_ms = attn_flops() / (PEAK_FP32 * FILL * 1e9) * 1e3
    # QK and xV are the same number of FLOPs. A fitted kernel spends the same time on each.
    fast = {
        "qk_ms": gemm_ms / 2,
        "av_ms": gemm_ms / 2,
        "silu_ms": got["silu_ms"],
        "pack_ms": 0.0,
    }
    bars = [("Measured\n8 threads", got), ("QK and ×V\nat 60% of one CCD", fast)]

    style()
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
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
        ax.bar(x, vals, 0.55, bottom=bottom, color=color, edgecolor="white", lw=0.4, label=name)
        bottom = bottom + vals

    for i, (_, bar) in enumerate(bars):
        total = sum(bar[k] for k, _, _ in series)
        share = 100.0 * bar["silu_ms"] / total
        ax.text(i, total + 6, f"{total:.0f} ms", ha="center", va="bottom", fontsize=8.5, color=C["ink"])
        ax.text(i, total - bar["silu_ms"] / 2 if i else bar["qk_ms"] + bar["av_ms"] + bar["silu_ms"] / 2,
                "", ha="center", va="center")
        ax.text(
            i + 0.34,
            bar["qk_ms"] + bar["av_ms"] + bar["silu_ms"] * 0.5,
            f"SiLU {share:.0f}%",
            ha="left",
            va="center",
            fontsize=8.0,
            color=C["gold"],
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels([name for name, _ in bars])
    ax.set_ylabel("Attention (ms)")
    ax.set_ylim(0, got["wall_ms"] * 1.18)
    ax.set_xlim(-0.55, 1.85)
    ax.set_title("L = 4096,  full causal,  same FLOPs")
    ax.legend(loc="upper right", ncol=4)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    fig.text(
        0.01,
        0.01,
        "Right bar is a model.  SiLU stays at the measured time.  One CCD = 8 cores at 2.55 GHz.",
        fontsize=8.0,
        color=C["mute"],
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.20)
    print(
        f"measured qk={got['qk_ms']:.1f} av={got['av_ms']:.1f} "
        f"silu={got['silu_ms']:.1f} pack={got['pack_ms']:.1f}",
        flush=True,
    )
    print(
        f"fast qk={fast['qk_ms']:.1f} av={fast['av_ms']:.1f} silu={fast['silu_ms']:.1f}",
        flush=True,
    )
    save(fig, FIGS, "fig_hstu_9684x")


if __name__ == "__main__":
    main()
