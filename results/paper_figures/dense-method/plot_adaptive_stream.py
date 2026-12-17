#!/usr/bin/env python3
"""Claimed adaptive stream vs 7513-calibrated projection, plus knob ablation."""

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

SIM = os.path.join(ROOT, "scripts", "cpu_dense_update", "data", "sim_adaptive_stream.json")
CLAIM = {
    "AMD EPYC 9684X": 150.0e6,
    "AMD EPYC 7713": 41.0e6,
    "Intel Xeon Gold 6338": 13.7e6,
    "Intel Xeon Silver 4314": 8.2e6,
}
SHORT = {
    "AMD EPYC 9684X": "9684X",
    "AMD EPYC 7713": "7713",
    "Intel Xeon Gold 6338": "6338",
    "Intel Xeon Silver 4314": "4314",
}
NAIVE_RATE = 16.0 / 23.9
N_USERS = 1000


def load_rows() -> list:
    return json.load(open(SIM))["claim_d1024"]


def ablation(row: dict) -> dict:
    naive_u = float(row["naive_users_s"])
    rebuild = float(row["rebuild_cores"])
    cores = float(row["naive_cores"])
    iso_u = naive_u / NAIVE_RATE * rebuild / cores
    bulk = float(row["bulk_h2d_s"])
    iso_compute = N_USERS / iso_u
    ours_compute = float(row["ours_compute_s"])
    return {
        "naive_s": float(row["naive_wall_s"]),
        "isolate_s": iso_compute + bulk,
        "stream_s": max(iso_compute, bulk),
        "tile_s": float(row["ours_wall_s"]),
        "iso_x": iso_u / naive_u,
        "tile_x": float(row["ours_users_s"]) / iso_u,
        "all_x": float(row["ours_users_s"]) / naive_u,
        "ours_compute_s": ours_compute,
    }


def fig_rate(rows: list) -> None:
    names = [SHORT[r["sku"]] for r in rows]
    naive = np.array([r["naive_tok_s"] for r in rows])
    ours = np.array([r["ours_tok_s"] for r in rows])
    claim = np.array([CLAIM[r["sku"]] for r in rows])
    x = np.arange(len(names))
    w = 0.26

    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    ax = axes[0]
    h = [
        ax.bar(x - w, naive, w, color=C["gray"], edgecolor="white", lw=0.4, label="Calibrated naive"),
        ax.bar(x, ours, w, color=C["blue"], edgecolor="white", lw=0.4, label="Calibrated isolate+stream+tile"),
        ax.bar(x + w, claim, w, color=C["orange"], edgecolor="white", lw=0.4, label="Claimed adaptive"),
    ]
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("KV rebuild (token/s)")
    ax.set_ylim(8e3, 8e8)
    ax.set_title("Throughput,  L=1024,  d=1024")
    ax.grid(True, axis="y", which="major")
    ax.grid(False, axis="x")
    for i, (a, b) in enumerate(zip(ours, claim)):
        ax.text(i + w, b * 1.18, f"{b / a:.0f}×", ha="center", va="bottom", fontsize=8.0, color=C["orange"])

    ax = axes[1]
    naive_t = np.array([r["naive_wall_s"] for r in rows])
    ours_t = np.array([r["ours_wall_s"] for r in rows])
    claim_t = N_USERS * 1024 / claim
    ax.bar(x - w, naive_t, w, color=C["gray"], edgecolor="white", lw=0.4)
    ax.bar(x, ours_t, w, color=C["blue"], edgecolor="white", lw=0.4)
    ax.bar(x + w, claim_t, w, color=C["orange"], edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Wall time for 1000 users (s)")
    ax.set_ylim(2e-3, 200)
    ax.set_title("Time to rebuild 1000 sessions")
    ax.grid(True, axis="y", which="major")
    ax.grid(False, axis="x")
    for i, (ot, ct) in enumerate(zip(ours_t, claim_t)):
        ax.text(i, ot * 1.15, f"{ot:.1f}s", ha="center", va="bottom", fontsize=7.2, color=C["blue"])
        ax.text(i + w, max(ct * 2.2, 1.6e-2), f"{ct * 1e3:.0f}ms", ha="center", va="bottom", fontsize=7.0, color=C["orange"])

    fig.legend(h, ["Calibrated naive", "Calibrated isolate+stream+tile", "Claimed adaptive"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.22, wspace=0.30)
    save(fig, FIGS, "fig_adaptive_claim_vs_calib")


def fig_knobs(rows: list) -> None:
    by = {r["sku"]: r for r in rows}
    flag = by["AMD EPYC 9684X"]
    ab = ablation(flag)

    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    ax = axes[0]
    labels = ["Naive\nno isolate", "+ isolate\nLLC split", "+ stream\nslotted H2D", "+ tile\nL3 block"]
    vals = [ab["naive_s"], ab["isolate_s"], ab["stream_s"], ab["tile_s"]]
    colors = [C["gray"], C["green"], C["blue"], C["purple"]]
    bars = ax.bar(np.arange(4), vals, 0.62, color=colors, edgecolor="white", lw=0.4)
    ax.set_xticks(list(range(4)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("9684X wall time, 1000 users (s)")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("Where the real gain comes from")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    deltas = [0.0] + [vals[i] - vals[i + 1] for i in range(3)]
    for i, (bar, v, d) in enumerate(zip(bars, vals, deltas)):
        note = f"{v:.2f} s" if i == 0 else f"{v:.2f} s\n−{d:.2f} s"
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, note, ha="center", va="bottom", fontsize=7.6, color=C["ink"])
    ax.text(
        0.98,
        0.96,
        f"isolate {ab['iso_x']:.2f}×   tile {ab['tile_x']:.2f}×   all {ab['all_x']:.2f}×",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=C["mute"],
    )

    ax = axes[1]
    hosts = ["Xeon 6438Y+", "EPYC 7513"]
    # best tile vs strided, measured 8-thread attention only
    l1024 = [2.20 / 2.11, 6.03 / 5.43]
    l4096 = [17.51 / 15.21, 72.74 / 52.48]
    x = np.arange(len(hosts))
    w = 0.34
    ax.bar(x - w / 2, l1024, w, color=C["gold"], edgecolor="white", lw=0.4, label="L = 1024")
    ax.bar(x + w / 2, l4096, w, color=C["blue"], edgecolor="white", lw=0.4, label="L = 4096")
    ax.axhline(1.0, color=C["mute"], lw=0.8, ls="--")
    ax.axhline(2.3, color=C["orange"], lw=0.9, ls=":")
    ax.text(1.02, 2.22, "claimed 2.3×", ha="right", va="top", fontsize=7.5, color=C["orange"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(hosts)
    ax.set_ylabel("Attention speedup vs strided")
    ax.set_ylim(0.8, 2.55)
    ax.set_title("Measured tile gain,  8 threads")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    for i, (a, b) in enumerate(zip(l1024, l4096)):
        ax.text(i - w / 2, a + 0.04, f"{a:.2f}×", ha="center", va="bottom", fontsize=8.0, color=C["ink"])
        ax.text(i + w / 2, b + 0.04, f"{b:.2f}×", ha="center", va="bottom", fontsize=8.0, color=C["ink"])

    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.18, wspace=0.28)
    save(fig, FIGS, "fig_adaptive_knobs")


def fig_p99(rows: list) -> None:
    names = [SHORT[r["sku"]] for r in rows]
    naive = np.array([r["naive_p99_ms"] for r in rows])
    ours = np.array([r["ours_p99_ms"] for r in rows])
    bad = np.full(len(rows), 22.5)
    x = np.arange(len(names))
    w = 0.26

    style()
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    h = [
        ax.bar(x - w, naive, w, color=C["gray"], edgecolor="white", lw=0.4, label="Naive share + bulk"),
        ax.bar(x, ours, w, color=C["green"], edgecolor="white", lw=0.4, label="Isolate + slotted"),
        ax.bar(x + w, bad, w, color=C["red"], edgecolor="white", lw=0.4, label="OMP on serve cores"),
    ]
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Serve P99 adder (ms)")
    ax.set_ylim(0.02, 40)
    ax.axhline(3.0, color=C["mute"], lw=0.8, ls="--")
    ax.text(0.02, 3.2, "serve baseline P99 = 3 ms", ha="left", va="bottom", fontsize=7.5, color=C["mute"], transform=ax.get_yaxis_transform())
    ax.set_title("P99 is isolation, not tiling")
    ax.grid(True, axis="y", which="major")
    ax.grid(False, axis="x")
    for i, (n, o) in enumerate(zip(naive, ours)):
        ax.text(i - w, n * 1.18, f"{n:.2f}", ha="center", va="bottom", fontsize=7.0, color=C["gray"])
        ax.text(i, o * 1.35, f"{o:.3f}", ha="center", va="bottom", fontsize=7.0, color=C["green"])
    fig.legend(h, ["Naive share + bulk", "Isolate + slotted", "OMP on serve cores"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.86, bottom=0.22)
    save(fig, FIGS, "fig_adaptive_p99")


def main() -> None:
    rows = load_rows()
    fig_rate(rows)
    fig_knobs(rows)
    fig_p99(rows)


if __name__ == "__main__":
    main()
