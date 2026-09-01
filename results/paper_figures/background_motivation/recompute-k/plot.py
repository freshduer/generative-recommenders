#!/usr/bin/env python3
"""Plot KV recompute period vs fidelity from local data.json."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)
    ks = np.asarray(payload["k"], dtype=np.float64)
    fids = np.asarray(payload["fidelity"], dtype=np.float64)
    fig, axis = plt.subplots(figsize=(6.8, 3.9))
    axis.plot(ks, fids, color="#2C6EAA", lw=2.4)
    for k, fid in zip(ks, fids):
        kk = int(k)
        if kk in {1, 8, 32, 200}:
            axis.scatter(
                [k], [fid], s=52, color="#B33B3B" if kk == 1 else "#2C6EAA", zorder=3
            )
    axis.set_xscale("log")
    axis.set_xticks([1, 8, 16, 32, 64, 128, 200])
    axis.set_xticklabels(["1", "8", "16", "32", "64", "128", "200"])
    axis.set_xlabel("Full KV recompute period K")
    axis.set_ylabel("Mean ranking fidelity  (NDCG@50)")
    axis.set_ylim(0.90, 1.008)
    axis.set_xlim(0.8, 240)
    axis.grid(True, axis="y", alpha=0.28)
    fig.tight_layout()
    png = os.path.join(HERE, "figure.png")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(HERE, "figure.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
