#!/usr/bin/env python3
"""CPU-unique HSTU operator figure. Does not claim GPU window skip."""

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

BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update", "hstu_cpu_ops_bench.json")


def main() -> None:
    payload = json.load(open(BENCH))
    style()
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.35))

    attn = payload["attention"]
    labels = [f"{r['length'] // 1024}k" for r in attn]
    x = np.arange(len(labels))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, [r["ours_ms"] for r in attn], w, color=C["green"], edgecolor="white", lw=0.4, label="AVX SiLU")
    ax.bar(x + w / 2, [r["scalar_ms"] for r in attn], w, color=C["gray"], edgecolor="white", lw=0.4, label="Scalar SiLU")
    for i, row in enumerate(attn):
        ax.text(
            i + w / 2,
            row["scalar_ms"] + 8,
            f"{row['scalar_ms'] / row['ours_ms']:.1f}×",
            ha="center",
            fontsize=8,
            color=C["mute"],
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("L  (full causal)")
    ax.set_ylabel("Attention (ms)")
    ax.set_title("HSTU score is elementwise")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    score = payload["score"]
    ax = axes[1]
    names = ["SiLU AVX", "Softmax", "SiLU scalar"]
    vals = [score["silu_avx"] * 1e3, score["softmax"] * 1e3, score["silu_scalar"] * 1e3]
    colors = [C["green"], C["gold"], C["gray"]]
    ax.bar(names, vals, 0.62, color=colors, edgecolor="white", lw=0.4)
    ax.set_ylabel("64×64 tile (µs)")
    ax.set_title("Score op on CPU")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.text(0, vals[0] + 4, f"{score['silu_vs_softmax']:.2f}× vs softmax", ha="center", fontsize=7.5, color=C["mute"])

    pre = payload["prefill"]
    one = pre["one_layer"]
    ax = axes[2]
    last_full = one["ln_ms"] + one["uvqk_ms"] + one["attn_ms"] + one["out_ms"]
    cats = ["Last layer\nfull", "Last layer\nK/V only", "5-layer\nfull", "5-layer\nlast=KV"]
    vals = [last_full, pre["last_layer_kv_ms"], pre["full_ms"], pre["last_kv_only_ms"]]
    colors = [C["gray"], C["green"], C["gray"], C["green"]]
    ax.bar(cats, vals, 0.62, color=colors, edgecolor="white", lw=0.4)
    ax.text(1, vals[1] + max(vals) * 0.03, f"{last_full / vals[1]:.1f}×", ha="center", fontsize=8, color=C["green"])
    ax.text(3, vals[3] + max(vals) * 0.03, f"{pre['speedup']:.2f}×", ha="center", fontsize=8, color=C["green"])
    ax.set_ylabel("ms")
    ax.set_title("Rebuild does not need last attn")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.18, wspace=0.36)
    save(fig, FIGS, "fig_hstu_cpu_ops")
    print("score", {k: round(score[k], 4) for k in ("silu_avx", "softmax", "silu_scalar", "silu_vs_softmax")})
    print("attn4096 ours/scalar/nopack", round(attn[-1]["ours_ms"], 1), round(attn[-1]["scalar_ms"], 1), round(attn[-1]["nopack_ms"], 1))
    print("last layer", round(last_full, 1), "->", round(pre["last_layer_kv_ms"], 1))


if __name__ == "__main__":
    main()
