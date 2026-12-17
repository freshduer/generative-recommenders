#!/usr/bin/env python3
"""Before/after L3 interference as the gather tail across three 8 s windows.

Raw per-iteration traces were not saved. Each point is one harvest of ~1600
serve iterations on healthy gpu25 EPYC 7513. The same-L3 case does not share
serve cores.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from _style import C, FIGS, ROOT, save, style

BENCH = os.path.join(
    ROOT, "scripts/cpu_dense_update/data/gpu25_epyc7513/interference_bench.json"
)


def reps(payload: dict, name: str, key: str) -> list:
    rows = sorted(payload["results"][name], key=lambda r: int(r["rep"]))
    return [float(r[key]) for r in rows]


def main() -> None:
    d = json.load(open(BENCH))
    series = [
        ("No rebuild", "base", C["gray"]),
        ("Same L3, other cores", "rb-same-ccd", C["gold"]),
        ("Other L3 (other CCD)", "rb-other-ccd", C["green"]),
    ]
    x = np.arange(3)

    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))

    ax = axes[0]
    for label, key, color in series:
        p50 = reps(d, key, "cpu_gather_p50")
        p99 = reps(d, key, "cpu_gather_p99")
        ax.fill_between(x, p50, p99, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, p50, color=color, marker="o", lw=1.6, label=f"{label}  P50")
        ax.plot(x, p99, color=color, marker="s", lw=1.6, ls="--", label=f"{label}  P99")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["window 1", "window 2", "window 3"])
    ax.set_ylabel("serve gather (ms)")
    ax.set_ylim(0.25, 0.82)
    ax.set_title("Same L3 opens the tail every window")
    ax.legend(loc="upper left", ncol=1, fontsize=7.4)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.text(0.98, 0.04, "8 s · ~1600 iters / window", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color=C["mute"])

    ax = axes[1]
    names = ["No rebuild", "Same L3", "Other L3"]
    colors = [s[2] for s in series]
    gap = []
    for _, key, _ in series:
        p50 = np.array(reps(d, key, "cpu_gather_p50"))
        p99 = np.array(reps(d, key, "cpu_gather_p99"))
        gap.append(p99 - p50)
    gap = np.array(gap)
    x = np.arange(3)
    med = np.median(gap, axis=1)
    lo = med - gap.min(axis=1)
    hi = gap.max(axis=1) - med
    ax.bar(x, med, 0.55, color=colors, edgecolor="white", lw=0.4)
    ax.errorbar(x, med, yerr=[lo, hi], fmt="none", ecolor=C["ink"], elinewidth=1.1, capsize=3)
    for i, v in enumerate(med):
        ax.text(i, v + 0.025, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.2, color=C["ink"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("gather jitter  P99 − P50  (ms)")
    ax.set_ylim(0, 0.55)
    ax.set_title("Jitter width, not the median")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.16, wspace=0.32)
    save(fig, FIGS, "fig_l3_fluctuation")


if __name__ == "__main__":
    main()
