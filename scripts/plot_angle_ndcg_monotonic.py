#!/usr/bin/env python3
"""
Plot monotonic relationship between user embedding angle and NDCG.

Input: results.json produced by `scripts/run_true_kv_angle_sidecar.py`.

The JSON stores per-visit:
  - stale/corrected: angle_deg, ndcg10_graded, ndcg100_graded (optional)

Output: plots showing NDCG vs angle, with points sorted by angle.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation without scipy."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size < 2:
        return float("nan")

    def rankdata(a: np.ndarray) -> np.ndarray:
        # Average ranks for ties
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        # handle ties by averaging
        uniq, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        # For each tie group, replace ranks by mean rank
        for ui, c in enumerate(counts):
            if c <= 1:
                continue
            mask = inv == ui
            ranks[mask] = ranks[mask].mean()
        return ranks

    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx**2).sum() * (ry**2).sum()))
    if denom < 1e-12:
        return float("nan")
    return float((rx * ry).sum() / denom)


def _extract_points(per_visit: List[Dict[str, Any]], which: str) -> Dict[str, np.ndarray]:
    xs_angle: List[float] = []
    ys_ndcg10: List[float] = []
    ys_ndcg100: List[float] = []

    for r in per_visit:
        pack = r[which]
        xs_angle.append(float(pack["angle_deg"]))
        ys_ndcg10.append(float(pack["ndcg10_graded"]))
        if "ndcg100_graded" in pack:
            ys_ndcg100.append(float(pack["ndcg100_graded"]))

    out: Dict[str, np.ndarray] = {
        "angle_deg": np.asarray(xs_angle, dtype=np.float64),
        "ndcg10_graded": np.asarray(ys_ndcg10, dtype=np.float64),
    }
    if len(ys_ndcg100) > 0:
        out["ndcg100_graded"] = np.asarray(ys_ndcg100, dtype=np.float64)
    return out


def _plot_one_axis(
    ax: plt.Axes,
    angle: np.ndarray,
    ndcg: np.ndarray,
    label: str,
    color: str,
    connect: bool,
    do_fit: bool,
) -> None:
    order = np.argsort(angle)  # monotonic look: sort by angle
    x = angle[order]
    y = ndcg[order]
    if connect:
        ax.plot(x, y, "-", color=color, lw=1.6, alpha=0.85, label=label)
    ax.scatter(x, y, s=28, color=color, alpha=0.65, label=label)

    if do_fit and x.size >= 2:
        # Simple linear trend line: motivation-friendly, low clutter.
        a, b = np.polyfit(x, y, deg=1)  # y ≈ a*x + b
        xline = np.array([float(x.min()), float(x.max())], dtype=np.float64)
        yline = a * xline + b
        ax.plot(
            xline,
            yline,
            "--",
            color=color,
            lw=2.0,
            alpha=0.8,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results-json",
        action="append",
        required=True,
        help="Path(s) to results.json from run_true_kv_angle_sidecar.py.",
    )
    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--connect",
        action="store_true",
        help="Connect points after sorting by angle (may look crossing).",
    )
    p.add_argument(
        "--no-fit",
        action="store_true",
        help="Disable linear fit trend line.",
    )
    args = p.parse_args()

    os.makedirs(args.output_dir or ".", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    fig.subplots_adjust(wspace=0.28)

    has_ndcg100 = False
    any_points = False

    palette = ["C0", "C1", "C2", "C3", "C4", "C5"]
    for idx_path, path in enumerate(args.results_json):
        with open(path) as f:
            data = json.load(f)
        dataset = data.get("dataset", os.path.basename(os.path.dirname(path)))
        per_visit = data["per_visit"]

        stale = _extract_points(per_visit, "stale")
        corr = _extract_points(per_visit, "corrected")

        # ndcg@10 axis (stale only)
        any_points = True
        ax0 = axes[0]
        _plot_one_axis(
            ax0,
            stale["angle_deg"],
            stale["ndcg10_graded"],
            label=f"{dataset} stale ndcg@10",
            color=palette[idx_path % len(palette)],
            connect=args.connect,
            do_fit=not args.no_fit,
        )

        rho_s = _spearman(stale["angle_deg"], stale["ndcg10_graded"])
        ax0.set_title(
            "NDCG@10 vs user angle (sorted by angle)\n"
            f"Spearman (stale): {rho_s:.3f}"
        )
        ax0.set_xlabel("angle to oracle (deg)")
        ax0.set_ylabel("NDCG@10 (graded)")
        ax0.grid(True, alpha=0.3)

        # ndcg@100 axis (optional, stale only)
        ax1 = axes[1]
        if "ndcg100_graded" in stale:
            has_ndcg100 = True
            _plot_one_axis(
                ax1,
                stale["angle_deg"],
                stale["ndcg100_graded"],
                label=f"{dataset} stale ndcg@100",
                color=palette[idx_path % len(palette)],
                connect=args.connect,
                do_fit=not args.no_fit,
            )
            rho_s100 = _spearman(stale["angle_deg"], stale["ndcg100_graded"])
            ax1.set_title(
                "NDCG@100 vs user angle (sorted by angle)\n"
                f"Spearman (stale): {rho_s100:.3f}"
            )
            ax1.set_xlabel("angle to oracle (deg)")
            ax1.set_ylabel("NDCG@100 (graded)")
            ax1.grid(True, alpha=0.3)
        else:
            ax1.set_axis_off()

    if not any_points:
        raise RuntimeError("No data points found in provided results.json.")

    # Put legend only if it's not too cluttered.
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower right") if has_ndcg100 else None

    out_dir = args.output_dir or os.getcwd()
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "plots", "H_angle_ndcg_monotonic.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    main()

