#!/usr/bin/env python3
"""Where CPU Green-KV rebuild hurts serving, and which knob removes it.

Reads the bench JSONs written by scripts/cpu_dense_update/bench_interference.py
(main + followup suites). Does not re-measure.
"""

from __future__ import annotations

import json
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _style import FIGS, ROOT

HERE = os.path.abspath(os.path.dirname(__file__))
BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update")
sys.path.insert(0, BENCH)
from archive_load import best_archive, load_json, load_profiles  # noqa: E402
from summarize_interference import summarize  # noqa: E402

C = {
    "ink": "#1F2328",
    "mute": "#5C6370",
    "grid": "#E6EBF0",
    "gather": "#C47A2C",
    "xfer": "#1F4E79",
    "gpu": "#5B6570",
    "host": "#B9C0C8",
    "bad": "#B33B3B",
    "good": "#2E7D4F",
}
STAGE_COLOR = [("cpu_gather", "CPU gather", C["gather"]), ("xfer", "H2D / UVA gather", C["xfer"]),
               ("gpu", "GPU ranker", C["gpu"]), ("host_other", "host other", C["host"])]


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "axes.edgecolor": C["ink"],
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": C["grid"],
            "grid.linewidth": 0.55,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def load(name):
    arch = best_archive(name)
    if arch:
        raw = load_json(os.path.join(arch, name))
        return summarize(raw) if raw else {}, arch
    path = os.path.join(BENCH, name)
    if os.path.isfile(path):
        return summarize(json.load(open(path))), BENCH
    return {}, BENCH


def breakdown(ax, table, names, title, xmax=20.0):
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for key, label, color in STAGE_COLOR:
        vals = np.array([table[n][f"{key}_p50"] for n in names])
        ax.barh(y, vals, left=left, color=color, height=0.62, label=label, edgecolor="white", linewidth=0.4)
        left += vals
    p99 = np.array([table[n]["e2e_p99"] for n in names])
    ax.scatter(np.minimum(p99, xmax), y, marker="|", s=160, color=C["bad"], zorder=5, label="e2e p99")
    for yi, v in zip(y, p99):
        if v > xmax:
            ax.text(xmax * 0.98, yi + 0.38, f"p99 {v:.0f}→", ha="right", va="center", fontsize=8.5, color=C["bad"])
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("ms per serve iteration (stacked p50; tick = e2e p99)")
    ax.set_title(title, loc="left")


def main() -> None:
    style()
    main_t, arch = load("interference_bench.json")
    fup, _ = load("interference_followup.json")
    merged = dict(main_t)
    for k, v in fup.items():
        merged[f"{k}*"] = v
    fig = plt.figure(figsize=(15, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    names = ["base", "rb-shared", "rb-shared-idle", "rb-smt", "rb-disjoint", "rb-disjoint-8t", "rb-remote", "naive"]
    breakdown(ax, main_t, [n for n in names if n in main_t], "(a) where the rebuild runs", xmax=16)
    ax.legend(loc="upper center", bbox_to_anchor=(1.15, 1.17), ncol=5, fontsize=8.5)

    ax = fig.add_subplot(gs[0, 1])
    names = ["base", "cp-bulk", "cp-burst", "cp-paced", "cp-slotted*", "rb+cp-bulk", "rb-nt+cp-bulk"]
    breakdown(ax, merged, [n for n in names if n in merged], "(b) how Green KV reaches HBM", xmax=10)

    ax = fig.add_subplot(gs[0, 2])
    names = ["base*", "nt-base*", "uva-base*", "nt-rb-disjoint", "uva-rb-disjoint", "uva-rb-shared",
             "isolated-nt*", "isolated-uva*", "isolated-uva-remote*"]
    breakdown(ax, merged, [n for n in names if n in merged], "(c) serve-side gather + full isolation", xmax=10)

    ax = fig.add_subplot(gs[1, 0])
    ax.grid(axis="both")
    for prefix, label, color in (("", "torch gather", C["gather"]), ("nt-", "NT gather", C["good"]),
                                 ("uva-", "UVA gather", C["xfer"])):
        xs, ys = [0.0], [fup.get(f"{prefix}base" if prefix else "base", {}).get("e2e_p50", np.nan)]
        for t in (2, 4, 8, 24):
            row = fup.get(f"{prefix}membw-{t}t")
            if row:
                xs.append(row["membw_gbps"])
                ys.append(row["e2e_p50"])
        ax.plot(xs, ys, marker="o", color=color, label=label)
    ax.set_xlabel("background DRAM traffic on GPU-local socket (GB/s)")
    ax.set_ylabel("serve e2e p50 (ms)")
    ax.set_title("(d) sensitivity to DRAM bandwidth", loc="left")
    ax.legend(fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    ax.grid(axis="both")
    for n in ("rb-shared", "rb-shared-idle", "rb-smt", "rb-disjoint", "rb-disjoint-8t", "rb-disjoint-bf16", "rb-remote"):
        if n not in main_t:
            continue
        r = main_t[n]
        color = C["bad"] if r["d_e2e_p99"] > 5 else (C["good"] if r["d_e2e_p50"] < 0.05 else C["gather"])
        ax.scatter(r["rebuild_users_per_s"], r["d_e2e_p50"], s=60, color=color, zorder=4)
        ax.annotate(n.replace("rb-", ""), (r["rebuild_users_per_s"], r["d_e2e_p50"]), fontsize=8.5,
                    xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color=C["mute"], lw=0.8)
    ax.set_xlabel("rebuild throughput (users/s, L=1024, 5 layers)")
    ax.set_ylabel("Δ serve e2e p50 vs base (ms)")
    ax.set_title("(e) rebuild throughput vs serve cost", loc="left")

    ax = fig.add_subplot(gs[1, 2])
    profiles = load_profiles()
    if profiles:
        prof = profiles[0]["rows"]
        rows = [r for r in prof if r["dtype"] == "fp32"]
        labels = [f"T={r['threads']} L={r['length']}" for r in rows]
        keys = ["gather", "layernorm", "uvqk_gemm", "attention", "out_elementwise", "out_gemm", "last_kv_gemm",
                "pack_bf16", "ring_write_plain"]
        cmap = plt.get_cmap("tab10")
        left = np.zeros(len(rows))
        y = np.arange(len(rows))[::-1]
        for i, k in enumerate(keys):
            vals = np.array([r["stage_ms"].get(k, 0.0) for r in rows])
            ax.barh(y, vals, left=left, color=cmap(i), height=0.62, label=k)
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("ms per user (fp32)")
        ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("(f) one-user CPU rebuild breakdown", loc="left")

    device = ""
    bench_path = os.path.join(arch or BENCH, "interference_bench.json")
    if os.path.isfile(bench_path):
        device = json.load(open(bench_path)).get("device", "")
    tag = os.path.basename(arch or "")
    fig.suptitle(
        f"CPU Green-KV rebuild vs GPU serving ({device or 'GPU'}, {tag}, 8 GiB host table)",
        x=0.01,
        ha="left",
        fontsize=13,
    )
    for ext in ("png", "pdf"):
        os.makedirs(FIGS, exist_ok=True)
        fig.savefig(os.path.join(FIGS, f"fig_appendix_bench.{ext}"), bbox_inches="tight", pad_inches=0.1)
    print("wrote", os.path.join(FIGS, "fig_appendix_bench.png"))


if __name__ == "__main__":
    main()
