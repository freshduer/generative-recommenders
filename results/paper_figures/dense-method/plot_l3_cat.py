#!/usr/bin/env python3
"""Latency-aware CAT: window P99 and rebuild ways. Simulated from measured traces."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

from _style import C, FIGS, ROOT, save, style

DATA = os.path.join(ROOT, "scripts/cpu_dense_update/data/l3_cat_sim.json")


def main() -> None:
    blob = json.load(open(DATA))
    iso = blob["policies"]["isolated"]
    full = blob["policies"]["static-full"]
    dyn = blob["policies"]["dynamic-cat"]
    x = np.arange(len(dyn["windows"]))

    style()
    plt.rcParams.update(
        {
            "font.size": 12.5,
            "axes.labelsize": 13.5,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))

    ax = axes[0]
    ax.plot(x, [w["p99_ms"] for w in full["windows"]], color=C["orange"], lw=1.6, label="Static Full L3")
    ax.plot(x, [w["p99_ms"] for w in dyn["windows"]], color=C["blue"], lw=1.6, label="Latency-Aware CAT")
    ax.plot(x, [w["p99_ms"] for w in iso["windows"]], color=C["green"], lw=1.3, ls="--", label="Isolated")
    ax.axhline(blob["slo_ms"], color=C["mute"], lw=0.8, ls=":")
    ax.set_xlabel("Time Index")
    ax.set_ylabel("Serve P99 (ms)")
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0.0, 36.0)
    ax.legend(loc="upper right")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    ax = axes[1]
    ax.plot(x, [w["rebuild_ways"] for w in full["windows"]], color=C["orange"], lw=1.6, label="Static Full L3")
    ax.plot(x, [w["rebuild_ways"] for w in dyn["windows"]], color=C["blue"], lw=1.6, label="Latency-Aware CAT")
    ax.set_xlabel("Time Index")
    ax.set_ylabel("Rebuild L3 Ways")
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0.0, 16.0)
    ax.legend(loc="upper right")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.20, wspace=0.32)
    save(fig, FIGS, "fig_l3_cat")


if __name__ == "__main__":
    main()
