#!/usr/bin/env python3
"""Aggregate chronological hourly-dense policy runs."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ("freeze_all", "emb_5m", "emb_5m_dense_1h", "joint_5m")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path) as source:
        return [json.loads(line) for line in source if line.strip()]


def rolling(values: List[float], width: int = 12) -> List[float]:
    return [
        float(np.mean(values[max(0, index - width + 1) : index + 1]))
        for index in range(len(values))
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/dense_timescale_ablation/kuairand_hourly_v1",
    )
    args = parser.parse_args()

    summaries: Dict[str, Dict[str, Any]] = {}
    curves: Dict[str, List[Dict[str, Any]]] = {}
    for policy in POLICIES:
        summary_path = os.path.join(args.output_dir, policy, "summary.json")
        curve_path = os.path.join(args.output_dir, policy, "window_metrics.jsonl")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(summary_path)
        with open(summary_path) as source:
            summaries[policy] = json.load(source)
        curves[policy] = load_jsonl(curve_path)

    freeze_hr = float(summaries["freeze_all"]["sampled_hr@10"])
    freeze_ndcg = float(summaries["freeze_all"]["sampled_ndcg@10"])
    joint_hr = float(summaries["joint_5m"]["sampled_hr@10"])
    table = []
    for policy in POLICIES:
        summary = summaries[policy]
        hr = float(summary["sampled_hr@10"])
        ndcg = float(summary["sampled_ndcg@10"])
        table.append(
            {
                "policy": policy,
                "sampled_hr@10": hr,
                "sampled_ndcg@10": ndcg,
                "hr_gain_vs_freeze": hr - freeze_hr,
                "ndcg_gain_vs_freeze": ndcg - freeze_ndcg,
                "hr_gap_vs_joint": hr - joint_hr,
                "n_eval": summary["n_eval"],
                "embedding_update_minutes": summary["protocol"][
                    "embedding_update_minutes"
                ],
                "dense_update_minutes": summary["protocol"][
                    "dense_update_minutes"
                ],
                "emb_drift_l2": summary["emb_drift_l2"],
                "dense_drift_l2": summary["dense_drift_l2"],
            }
        )

    with open(os.path.join(args.output_dir, "summary_table.json"), "w") as output:
        json.dump(table, output, indent=2)

    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for policy in POLICIES:
        rows = curves[policy]
        hours = [float(row["elapsed_hours"]) for row in rows]
        axes[0].plot(
            hours,
            rolling([float(row["sampled_hr@10"]) for row in rows]),
            label=policy,
        )
        axes[1].plot(
            hours,
            rolling([float(row["sampled_ndcg@10"]) for row in rows]),
            label=policy,
        )
    axes[0].set_ylabel("Sampled HR@10 (1h rolling)")
    axes[1].set_ylabel("Sampled NDCG@10 (1h rolling)")
    for axis in axes:
        axis.set_xlabel("Online elapsed hours")
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "policy_quality_over_time.png"), dpi=160)
    plt.close(fig)

    labels = [row["policy"] for row in table]
    gains = [row["hr_gain_vs_freeze"] for row in table]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, gains)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Sampled HR@10 gain vs freeze_all")
    axis.tick_params(axis="x", rotation=15)
    axis.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "hr_gain_vs_freeze.png"), dpi=160)
    plt.close(fig)

    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
