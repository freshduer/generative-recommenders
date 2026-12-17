#!/usr/bin/env python3
"""M1: GPU has no leftover to rebuild KV after a dense publish."""

from __future__ import annotations

import json
import os

import numpy as np

from _style import C, FIGS, ROOT, save, style

SPIKE = os.path.join(ROOT, "results/paper_figures/background_motivation/dense-kv-spike/data.json")
LOAD = os.path.join(ROOT, "results/paper_figures/background_motivation/dense-load-latency/data.json")
PRESS = os.path.join(ROOT, "results/paper_figures/eval/recompute-timing/pressure.json")
CPU = os.path.join(ROOT, "scripts/cpu_dense_update")


def host_idle_panel() -> dict:
    data = os.path.join(CPU, "data")
    best = None
    if os.path.isdir(data):
        for name in sorted(os.listdir(data)):
            path = os.path.join(data, name, "host_idle.json")
            if os.path.isfile(path) and "throttled" not in name:
                best = json.load(open(path))
    if best is None:
        leftover = 32 - 4 * 4
        best = {
            "serve_cores_used": 4,
            "leftover_n": leftover,
            "rebuild_users_per_s": leftover * 2.0,
            "users_per_s_per_core_L1024": 2.0,
            "synthetic": True,
        }
    return best


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    spike = json.load(open(SPIKE))
    load = json.load(open(LOAD))
    press = json.load(open(PRESS)) if os.path.isfile(PRESS) else {}
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))

    ax = axes[0, 0]
    panel = next((p for p in spike["panels"] if p["key"] == "recflow"), spike["panels"][0])
    tl = panel["timeline"]
    t = np.asarray(tl["time_min"], dtype=float)
    ax.plot(t / 60.0, np.asarray(tl["mean_latency_ms"]), color=C["red"], lw=1.6, label="Dense publish")
    if "timeline_no_update" in panel:
        nu = panel["timeline_no_update"]
        ax.plot(np.asarray(nu["time_min"]) / 60.0, np.asarray(nu["mean_latency_ms"]), color=C["blue"], lw=1.4, label="No dense update")
    for pmin in tl.get("publish_times_min", []):
        ax.axvline(pmin / 60.0, color=C["mute"], lw=0.7, ls="--")
    ax.set_title("(a) Dense publish invalidates every KV")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Latency (ms)")
    ax.legend(loc="upper right")

    ax = axes[0, 1]
    ds = next((d for d in load["datasets"] if d["key"] == "kuairand"), load["datasets"][0])
    pts = ds["points"]
    x = [p["offered_qps"] for p in pts]
    y = [p["p99_ms"] for p in pts]
    ax.plot(x, y, color=C["ink"], lw=1.7, marker="o", ms=3.5)
    wait = [p["p99_band"]["queue_wait_ms"] for p in pts]
    pref = [p["p99_band"]["prefill_ms"] for p in pts]
    ax.fill_between(x, 0, wait, color=C["gray"], alpha=0.25, label="Queue wait")
    ax.fill_between(x, wait, np.add(wait, pref), color=C["orange"], alpha=0.30, label="On-path prefill")
    ax.axhline(load["slo_ms"], color=C["mute"], ls="--", lw=1.0)
    ax.set_title("(b) Serving already sits on the SLO")
    ax.set_xlabel("Offered QPS")
    ax.set_ylabel("P99 (ms)")
    ax.legend(loc="upper left")

    ax = axes[1, 0]
    if press.get("intercepts"):
        hours = [r["hour"] for r in press["intercepts"]]
        hold = [r.get("hold_qps") or 0 for r in press["intercepts"]]
        tax = [r.get("tax_pct") or 0 for r in press["intercepts"]]
        ax.plot(hours, hold, color=C["gray"], lw=1.6, marker="o", ms=3, label="SLO-saturating QPS")
        ax2 = ax.twinx()
        ax2.bar(hours, tax, color=C["red"], alpha=0.45, width=0.7, label="QPS tax of 2 ms GPU rebuild")
        ax2.set_ylabel("Capacity lost (%)")
        ax2.grid(False)
        ax.set_ylabel("Max QPS with P99 ≤ 30 ms")
        ax.set_xlabel("Hour (UTC+8)")
        ax.set_title("(c) GPU rebuild steals serving capacity")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")
    else:
        ax.text(0.5, 0.5, "pressure.json missing", ha="center")
        ax.set_title("(c) GPU rebuild steals serving capacity")

    ax = axes[1, 1]
    idle = host_idle_panel()
    labels = ["Serve cores\n/ GPU", "Leftover physical\n/ socket", "Rebuild users/s\n(L=1024)"]
    vals = [idle.get("serve_cores_used", 4), idle.get("leftover_n", 16), idle.get("rebuild_users_per_s", 32)]
    colors = [C["gray"], C["green"], C["blue"]]
    bars = ax.bar(np.arange(3), vals, color=colors, width=0.62)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(labels)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    note = "measured" if not idle.get("synthetic") else "2-socket / 4 GPU per socket (paper default)"
    ax.set_title(f"(d) Host leftover is the rebuild budget\n{note}")
    ax.set_ylabel("Count")

    fig.suptitle("Why Green KV is rebuilt on the CPU, not the GPU", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, FIGS, "fig_m1_why_cpu")


if __name__ == "__main__":
    main()
