#!/usr/bin/env python3
"""Plot RcLLM recompute-ratio sweep vs baseline."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_report(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def plot_sweep(report: Dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sweep: List[Dict[str, Any]] = report["sweep"]
    ratios = [r["recompute_ratio"] for r in sweep]
    hr10 = [r["metrics"]["hr@10"] for r in sweep]
    ndcg10 = [r["metrics"]["ndcg@10"] for r in sweep]
    delta_hr = [r["delta_hr10_vs_baseline"] for r in sweep]

    baseline_hr = report["baseline_metrics"]["hr@10"]
    rcllm_full_hr = report["rcllm_full_metrics"]["hr@10"]
    variant = report.get("variant_label", "rcllm")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(ratios, hr10, "o-", color="#2563eb", linewidth=2, markersize=7, label="RcLLM global-KV + recompute")
    ax.axhline(baseline_hr, color="#16a34a", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_hr:.4f})")
    ax.axhline(rcllm_full_hr, color="#dc2626", linestyle=":", linewidth=1.5, label=f"RcLLM full ({rcllm_full_hr:.4f})")
    ax.set_xlabel("Recompute ratio")
    ax.set_ylabel("HR@10")
    ax.set_title(f"HR@10 vs recompute ratio ({variant})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2.plot(ratios, delta_hr, "s-", color="#7c3aed", linewidth=2, markersize=7)
    ax2.axhline(0.0, color="#16a34a", linestyle="--", linewidth=1.5, label="Baseline parity")
    ax2.axhline(-0.01, color="#f59e0b", linestyle=":", linewidth=1.2, label="-1% threshold")
    ax2.set_xlabel("Recompute ratio")
    ax2.set_ylabel("ΔHR@10 vs baseline")
    ax2.set_title("Accuracy gap vs baseline")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    p1 = os.path.join(out_dir, "01_hr10_vs_recompute_ratio.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    fig2, ax3 = plt.subplots(figsize=(7, 4.5))
    ax3.plot(ratios, ndcg10, "^-", color="#0891b2", linewidth=2, markersize=7)
    ax3.axhline(report["baseline_metrics"]["ndcg@10"], color="#16a34a", linestyle="--", label="Baseline NDCG@10")
    ax3.set_xlabel("Recompute ratio")
    ax3.set_ylabel("NDCG@10")
    ax3.set_title(f"NDCG@10 vs recompute ratio ({variant})")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)
    fig2.tight_layout()
    p2 = os.path.join(out_dir, "02_ndcg10_vs_recompute_ratio.png")
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)

    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results/rcllm_recompute_sweep",
    )
    parser.add_argument("--json", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    json_path = args.json or os.path.join(args.results_dir, "recompute_sweep.json")
    out_dir = args.out_dir or os.path.join(args.results_dir, "plots")
    report = _load_report(json_path)
    plot_sweep(report, out_dir)


if __name__ == "__main__":
    main()
