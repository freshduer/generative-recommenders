#!/usr/bin/env python3
"""Summarize generic temporal update-frequency policies and emit comparison plots."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ("freeze_all", "emb_micro", "emb_micro_dense_macro", "joint_micro")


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
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--roll-windows", type=int, default=12)
    args = parser.parse_args()

    summaries: Dict[str, Dict[str, Any]] = {}
    curves: Dict[str, List[Dict[str, Any]]] = {}
    for policy in POLICIES:
        summary_path = os.path.join(args.output_dir, policy, "summary.json")
        curve_path = os.path.join(args.output_dir, policy, "window_metrics.jsonl")
        with open(summary_path) as source:
            summaries[policy] = json.load(source)
        curves[policy] = load_jsonl(curve_path)

    freeze = summaries["freeze_all"]["sampled_hr@10"]
    joint = summaries["joint_micro"]["sampled_hr@10"]
    table = []
    for policy in POLICIES:
        summary = summaries[policy]
        hr = summary["sampled_hr@10"]
        table.append(
            {
                "dataset": summary["dataset"],
                "policy": policy,
                "sampled_hr@10": hr,
                "sampled_ndcg@10": summary["sampled_ndcg@10"],
                "hr_gain_vs_freeze": hr - freeze,
                "quality_retention_vs_joint": hr / joint if joint else None,
                "window_minutes": summary["window_minutes"],
                "dense_update_minutes": summary["dense_update_minutes"],
                "n_eval": summary["n_eval"],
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
        hours = [
            float(row.get("elapsed_time_hours", row.get("elapsed_hours", 0.0)))
            for row in rows
        ]
        axes[0].plot(
            hours,
            rolling([float(row["sampled_hr@10"]) for row in rows], args.roll_windows),
            label=policy,
        )
        axes[1].plot(
            hours,
            rolling(
                [float(row["sampled_ndcg@10"]) for row in rows], args.roll_windows
            ),
            label=policy,
        )
    axes[0].set_ylabel(f"Sampled HR@10 ({args.roll_windows}-win rolling)")
    axes[1].set_ylabel(f"Sampled NDCG@10 ({args.roll_windows}-win rolling)")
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

    joint_rows = curves["joint_micro"]
    joint_hr = {
        int(row["window_index"]): float(row["sampled_hr@10"]) for row in joint_rows
    }
    fig, axis = plt.subplots(figsize=(10, 4.5))
    for policy in POLICIES:
        rows = curves[policy]
        hours = []
        retention = []
        for row in rows:
            idx = int(row["window_index"])
            base = joint_hr.get(idx)
            if base is None or base <= 0:
                continue
            hours.append(
                float(row.get("elapsed_time_hours", row.get("elapsed_hours", 0.0)))
            )
            retention.append(float(row["sampled_hr@10"]) / base)
        axis.plot(hours, rolling(retention, args.roll_windows), label=policy)
    axis.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axis.set_xlabel("Online elapsed hours")
    axis.set_ylabel("HR@10 / joint_micro")
    axis.set_title("Quality retention vs joint")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "quality_retention_vs_joint.png"), dpi=160)
    plt.close(fig)

    print(json.dumps(table, indent=2))
    print(f"plots -> {plot_dir}")


if __name__ == "__main__":
    main()
