#!/usr/bin/env python3
"""C1: CPU rebuild fights embedding H2D — channels and the isolation ladder."""

from __future__ import annotations

import os
import sys

import numpy as np

from _style import C, FIGS, ROOT, save, style

sys.path.insert(0, os.path.join(ROOT, "scripts/cpu_dense_update"))
from archive_load import load_summaries  # noqa: E402


def _get(table, *names):
    for n in names:
        if n in table:
            return table[n]
    return None


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    pack = load_summaries()
    table = pack["table"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))

    ax = axes[0]
    rows = [
        ("torch", _get(table, "base", "base*")),
        ("NT store", _get(table, "nt-base", "nt-base*")),
        ("UVA", _get(table, "uva-base", "uva-base*")),
    ]
    names, gather, xfer, gpu = [], [], [], []
    for name, row in rows:
        if row is None:
            continue
        names.append(name)
        gather.append(row["cpu_gather_p50"])
        xfer.append(row["xfer_p50"])
        gpu.append(row["gpu_p50"])
    y = np.arange(len(names))[::-1]
    ax.barh(y, gather, color=C["gold"], label="CPU gather")
    ax.barh(y, xfer, left=gather, color=C["blue"], label="H2D / UVA")
    ax.barh(y, gpu, left=np.add(gather, xfer), color=C["gray"], label="GPU ranker")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("ms / serve iteration")
    ax.set_title("(a) Embedding path dominates the request")
    ax.legend(loc="lower right")

    ax = axes[1]
    channels = [
        ("shared cores", "rb-shared"),
        ("SCHED_IDLE", "rb-shared-idle"),
        ("SMT sibling", "rb-smt"),
        ("same CCD", "rb-same-ccd"),
        ("other CCD", "rb-other-ccd"),
        ("disjoint 8t", "rb-disjoint-8t"),
        ("remote socket", "rb-remote"),
        ("DRAM flood", "membw-disjoint"),
        ("bulk copy", "cp-bulk"),
        ("slotted copy", "cp-slotted", "cp-slotted*"),
    ]
    labs, d99 = [], []
    for item in channels:
        label, names = item[0], item[1:]
        row = _get(table, *names)
        if row is None:
            continue
        labs.append(label)
        d99.append(row.get("d_e2e_p99", 0.0))
    y = np.arange(len(labs))[::-1]
    colors = [C["red"] if v > 2 else (C["gold"] if v > 0.3 else C["green"]) for v in d99]
    ax.barh(y, d99, color=colors)
    ax.axvline(0, color=C["mute"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labs)
    ax.set_xlabel("Δ serve P99 (ms)")
    ax.set_title("(b) Interference channels")

    ax = axes[2]
    ladder = [
        ("naive", "naive"),
        ("cpuset", "rb-disjoint-8t"),
        ("+ slotted", "cp-slotted", "cp-slotted*"),
        ("+ NT gather", "isolated-nt", "isolated-nt*"),
        ("+ UVA", "isolated-uva", "isolated-uva*"),
        ("+ remote", "isolated-uva-remote", "isolated-uva-remote*"),
    ]
    p50, p99, thr, labels = [], [], [], []
    for item in ladder:
        row = _get(table, *item[1:])
        if row is None:
            continue
        labels.append(item[0])
        p50.append(row["e2e_p50"])
        p99.append(row["e2e_p99"])
        thr.append(row.get("rebuild_users_per_s", 0.0))
    x = np.arange(len(labels))
    ax.plot(x, p50, color=C["blue"], marker="o", lw=1.7, label="serve P50")
    ax.plot(x, p99, color=C["red"], marker="s", lw=1.7, label="serve P99")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("ms")
    ax2 = ax.twinx()
    ax2.plot(x, thr, color=C["green"], marker="D", lw=1.4, ls="--", label="rebuild users/s")
    ax2.set_ylabel("users / s")
    ax2.grid(False)
    ax.set_title("(c) Isolation ladder")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")

    tag = os.path.basename(pack.get("archive") or "")
    healthy = "healthy node" if pack.get("healthy") else "see archive note"
    fig.suptitle(f"Problem 1: CPU rebuild vs embedding H2D  ({tag or 'local'}, {healthy})", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, FIGS, "fig_c1_interference")


if __name__ == "__main__":
    main()
