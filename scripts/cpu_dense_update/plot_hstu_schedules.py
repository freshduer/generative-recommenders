#!/usr/bin/env python3
"""Rewrite the bench table as skip-only lookback cost and plot it."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.abspath(os.path.dirname(__file__))
INP = os.path.join(HERE, "hstu_schedule_bench.json")
FIG = os.path.join(
    HERE,
    "..",
    "..",
    "results",
    "paper_figures",
    "dense-method",
    "figs",
    "fig_hstu_window_skip.png",
)


def lookback(row: dict) -> int:
    if int(row["window"]) <= 0:
        return int(row["length"])
    return min(int(row["window"]), int(row["length"]))


def main() -> None:
    payload = json.load(open(INP))
    rows = payload["rows"]
    table = []
    for row in rows:
        lb = lookback(row)
        row["lookback"] = lb
        row["window_label"] = "full" if int(row["window"]) <= 0 else f"W={row['window']}"
        table.append(
            {
                "L": int(row["length"]),
                "lookback": lb,
                "window_label": row["window_label"],
                "skip_ms": float(row["skip_ms"]),
            }
        )
    table.sort(key=lambda r: (r["L"], -r["lookback"]))
    payload["schema"] = "hstu-attn-schedule-v2"
    payload["note"] = (
        "Read skip_ms at the same L while changing lookback. "
        "W=0 means no window (lookback=L). densems is a separate LLM-style baseline."
    )
    payload["skip_table"] = table
    with open(INP, "w") as handle:
        json.dump(payload, handle, indent=2)

    print("skip only  ·  same L, more lookback = slower")
    print(f"{'L':>6}  {'lookback':>8}  {'label':>8}  {'skip_ms':>8}")
    for row in table:
        print(f"{row['L']:6d}  {row['lookback']:8d}  {row['window_label']:>8}  {row['skip_ms']:8.2f}")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10.5,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#dde3ea",
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 150,
        }
    )
    colors = {512: "#5B6570", 1024: "#2C6EAA", 2048: "#C47A2C", 4096: "#2E7D4F"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    by_l = {}
    for row in table:
        by_l.setdefault(row["L"], []).append(row)
    for length, pts in by_l.items():
        pts = sorted(pts, key=lambda r: r["lookback"])
        ax.plot(
            [p["lookback"] for p in pts],
            [p["skip_ms"] for p in pts],
            color=colors.get(length, "#1F2328"),
            marker="o",
            lw=1.7,
            label=f"L={length}",
        )
    ax.set_xlabel("Lookback (tokens).  W=0 is plotted as lookback=L")
    ax.set_ylabel("Skip kernel (ms)")
    ax.set_title("Same sequence: looking farther back is slower")
    ax.legend(loc="upper left")
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.08)
    print("wrote", INP)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
