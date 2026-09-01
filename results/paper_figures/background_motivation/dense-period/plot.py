#!/usr/bin/env python3
"""Plot dense-period NDCG retention from local data.json."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.abspath(os.path.dirname(__file__))
STYLE = {
    "kuairec": ("#2C6EAA", "o"),
    "kuairand": ("#C45C26", "s"),
    "recflow": ("#4C8C5C", "D"),
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 11.5,
            "legend.fontsize": 9,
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
    never_h = float(payload["never_hours"])
    fig, axis = plt.subplots(figsize=(7.6, 3.9))
    for item in payload["series"]:
        color, marker = STYLE[item["key"]]
        hours = item["hours"]
        ys = item["retention"]
        axis.plot(hours, ys, color=color, marker=marker, lw=2.2, ms=6.5, label=item["label"])
        axis.plot(
            [hours[-1], never_h], [ys[-1], item["never"]],
            color=color, lw=1.3, ls="--", alpha=0.7,
        )
        axis.plot(
            [never_h], [item["never"]],
            marker=marker, color=color, ms=8.5, zorder=4,
            markerfacecolor="white", markeredgewidth=1.6,
        )
    axis.axhline(0.0, color="#8A8A8A", lw=1.0, ls=":", label="Frozen")
    axis.axhline(1.0, color="#D4893A", lw=1.0, ls="--", alpha=0.7, label="Joint 5 min")
    axis.set_xscale("log")
    axis.set_xticks([5 / 60.0, 0.25, 1.0, 6.0, 12.0, 24.0, never_h])
    axis.set_xticklabels(["5m", "15m", "1h", "6h", "12h", "24h", "never"])
    axis.set_xlim(5 / 60.0 * 0.75, never_h * 1.25)
    axis.set_ylim(-0.05, 1.12)
    axis.set_xlabel("Dense update period  (emb stream every 5 min)")
    axis.set_ylabel("NDCG@10 gain vs freeze  /  joint")
    axis.grid(True, axis="y", alpha=0.28)
    axis.legend(frameon=False, loc="lower left", handlelength=1.7, labelspacing=0.3)
    fig.tight_layout()
    png = os.path.join(HERE, "figure.png")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(HERE, "figure.pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(png)
    return png


if __name__ == "__main__":
    main()
