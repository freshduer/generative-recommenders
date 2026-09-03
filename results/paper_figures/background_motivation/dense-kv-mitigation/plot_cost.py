#!/usr/bin/env python3
"""Plot the three dual-dense costs: capacity, HBM pressure, cutover compute."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
C1 = "#2C6EAA"
C2 = "#C45C26"
C3 = "#4C8C5C"
C4 = "#B33B3B"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10,
            "axes.linewidth": 1.05,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#dde3ea",
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
        }
    )


def bar_pair(axis, labels, p50, p99, colors):
    x = np.arange(len(labels))
    w = 0.36
    axis.bar(x - w / 2, p50, w, color=colors, label="P50")
    axis.bar(x + w / 2, p99, w, color=colors, alpha=0.4, hatch="//", label="P99")
    axis.set_xticks(x)
    axis.set_xticklabels(labels)


def main() -> str:
    style()
    with open(os.path.join(HERE, "prod_cost.json")) as handle:
        cost = json.load(handle)
    with open(os.path.join(HERE, "prod_serving.json")) as handle:
        serving = json.load(handle)["phases"]
    r = cost["results"]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))

    axes[0].bar(
        ["1 dense", "2 dense"],
        [cost["max_users_one_dense"], cost["max_users_two_dense"]],
        color=[C1, C2],
        width=0.55,
    )
    axes[0].set_ylabel("Users whose KV fits")
    axes[0].set_title("HBM capacity", fontsize=11)
    axes[0].text(0, cost["max_users_one_dense"] + 12, "640", ha="center")
    axes[0].text(1, cost["max_users_two_dense"] + 12, "320", ha="center")

    one = r["one_dense_256"]
    two = r["two_dense_256"]
    bar_pair(
        axes[1],
        ["1 dense\n256 users\n4 GB", "2 dense\n256 users\n8 GB"],
        [one["p50_request_ms"], two["p50_request_ms"]],
        [one["p99_request_ms"], two["p99_request_ms"]],
        [C1, C2],
    )
    axes[1].set_ylabel("ms / request")
    axes[1].set_title("Same users, 2× KV in HBM", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8)

    bar_pair(
        axes[2],
        ["Hot-path\nappend", "Append+\nprefetch", "Naive\nprefill"],
        [
            serving["baseline_append"]["p50_request_ms"],
            serving["swr_append_plus_warmup"]["p50_request_ms"],
            serving["naive_full_prefill"]["p50_request_ms"],
        ],
        [
            serving["baseline_append"]["p99_request_ms"],
            serving["swr_append_plus_warmup"]["p99_request_ms"],
            serving["naive_full_prefill"]["p99_request_ms"],
        ],
        [C1, C3, C4],
    )
    axes[2].set_ylabel("ms / request")
    axes[2].set_title("Cutover on live GPU", fontsize=11)
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    png = os.path.join(HERE, "prod_cost.png")
    fig.savefig(png, dpi=300)
    fig.savefig(os.path.join(HERE, "prod_cost.pdf"))
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
