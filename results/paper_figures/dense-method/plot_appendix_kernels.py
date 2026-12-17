#!/usr/bin/env python3
"""Measured effect of CPU Green-KV rebuild. Reads data.json only."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _style import DATA as DATA_DIR, FIGS

HERE = os.path.abspath(os.path.dirname(__file__))
DATA = os.path.join(DATA_DIR, "appendix.json")

C = {
    "ink": "#1F2328",
    "mute": "#5C6370",
    "grid": "#E6EBF0",
    "mat": "#8A8F98",
    "py": "#C47A2C",
    "cpp": "#1F4E79",
    "serve": "#5B6570",
    "gpu": "#B33B3B",
    "cpu": "#2E7D4F",
    "rand": "#8A8F98",
    "qos": "#C47A2C",
    "tier": "#1F4E79",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "axes.edgecolor": C["ink"],
            "axes.linewidth": 1.05,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": C["grid"],
            "grid.linewidth": 0.55,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save(fig, stem: str) -> str:
    os.makedirs(FIGS, exist_ok=True)
    png = os.path.join(FIGS, f"{stem}.png")
    pdf = os.path.join(FIGS, f"{stem}.pdf")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(png, flush=True)
    return png


def load_data() -> dict:
    with open(DATA) as handle:
        return json.load(handle)


def annotate(ax, x, y, text, color):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=color,
        fontweight="bold",
    )


def plot_all() -> None:
    payload = load_data()
    kernels = payload["kernels"]
    isol = payload["isolation"]
    sim = payload["sim"]
    style()

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.85))
    fig.subplots_adjust(wspace=0.34)

    # ---- A kernel ----
    ax = axes[0]
    att = kernels["attention"]
    xs = [r["length"] for r in att]
    mat = [r["pytorch_materialize_ms"] for r in att]
    cpp = [r["cpp_tiled_ms"] for r in att]
    ax.plot(xs, mat, "o-", color=C["mat"], lw=1.8, ms=6.5, label="Build full L×L matrix")
    ax.plot(xs, cpp, "D-", color=C["cpp"], lw=2.0, ms=6.5, label="Our fused CPU kernel")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["256", "512", "1024"][: len(xs)])
    ax.set_xlabel("User history length")
    ax.set_ylabel("Attention time (ms)")
    ax.set_title("A   CPU kernel is actually usable")
    ax.legend(loc="upper left", fontsize=8.4)
    if mat[-1] and cpp[-1]:
        ax.annotate(
            f"{mat[-1] / cpp[-1]:.1f}× faster\nat length 1024",
            xy=(xs[-1], cpp[-1]),
            xytext=(xs[-1] * 0.42, cpp[-1] * 0.42),
            fontsize=8.6,
            color=C["cpp"],
            fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=C["cpp"], lw=1.1),
        )
    ax.text(0.03, -0.28, "Takeaway: host cores can rebuild KV, not just idle.", transform=ax.transAxes, fontsize=8.2, color=C["mute"])

    # ---- B isolation ----
    ax = axes[1]
    rows = {r["name"]: r for r in isol["rows"]}
    order = [("serve-only", "Serve\nonly", C["serve"]), ("gpu-bg", "Rebuild\non GPU", C["gpu"]), ("cpu-copy", "Rebuild\non CPU", C["cpu"])]
    x = np.arange(len(order))
    p50 = [rows[k]["p50_ms"] for k, _, _ in order]
    p99 = [rows[k]["p99_ms"] for k, _, _ in order]
    colors = [c for _, _, c in order]
    ax.bar(x - 0.18, p50, 0.34, color=colors, alpha=0.35, label="Typical (P50)")
    ax.bar(x + 0.18, p99, 0.34, color=colors, label="Tail (P99)")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in order])
    ax.set_ylabel("Request time on the GPU (ms)")
    ax.set_title("B   Serving is not disturbed")
    ax.legend(loc="upper left", fontsize=8.2, ncol=2)
    base = rows["serve-only"]["p99_ms"]
    gpu = rows["gpu-bg"]["p99_ms"]
    cpu = rows["cpu-copy"]["p99_ms"]
    annotate(ax, 1.18, gpu, f"+{(gpu / base - 1) * 100:.0f}% tail", C["gpu"])
    annotate(ax, 2.18, cpu, f"+{(cpu / base - 1) * 100:.0f}% tail", C["cpu"])
    ax.set_ylim(0, max(p99) * 1.28)
    ax.text(0.03, -0.28, "Takeaway: GPU-bg steals SMs.  CPU copy does not.", transform=ax.transAxes, fontsize=8.2, color=C["mute"])

    # ---- C coverage ----
    ax = axes[2]
    want = {
        ("cpu", "random"): (C["rand"], "--", 1.5, "CPU, random order"),
        ("cpu", "score"): (C["tier"], "-", 2.1, "CPU, high-value first"),
        ("cpu", "tier"): (C["cpu"], "-", 2.3, "CPU, GPU users first"),
        ("gpu_qos", "score"): (C["qos"], "-.", 1.6, "GPU with QoS cap"),
    }
    for row in sim["rows"]:
        key = (row["rebuild"], row["order"])
        if key not in want:
            continue
        color, ls, lw, label = want[key]
        tt = row.get("coverage_t") or []
        yy = row.get("coverage_y") or []
        if not tt:
            continue
        ax.plot(tt, [100 * v for v in yy], ls, color=color, lw=lw, label=label)
    ax.set_xlabel("Seconds after the new model is published")
    ax.set_ylabel("Next-hour traffic on new KV (%)")
    ax.set_title("C   Fresh model reaches real traffic")
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", fontsize=8.0)
    ax.text(0.03, -0.28, "Takeaway: same P99, far more users on the new model.", transform=ax.transAxes, fontsize=8.2, color=C["mute"])

    for axis in axes:
        for spine in axis.spines.values():
            spine.set_color(C["ink"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_appendix_kernels")


if __name__ == "__main__":
    plot_all()
