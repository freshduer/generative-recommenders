#!/usr/bin/env python3
"""Summarize dense-update-period sweep results into a table and plots."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


JOINT_POLICIES = {"joint_micro", "joint_5m", "joint"}
EMB_NEVER_POLICIES = {"emb_micro", "emb_5m", "emb_never"}
SWEEP_POLICIES = {"emb_micro_dense_macro", "emb_5m_dense_1h"}


def load_summaries(root: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(root)):
        if name in {"plots", "summary_table.json"}:
            continue
        path = os.path.join(root, name, "summary.json")
        if not os.path.isfile(path):
            # generic/kuairand runners write under <out>/<policy>/summary.json
            run_dir = os.path.join(root, name)
            if not os.path.isdir(run_dir):
                continue
            policy_dirs = [
                os.path.join(run_dir, child, "summary.json")
                for child in os.listdir(run_dir)
                if os.path.isdir(os.path.join(run_dir, child))
            ]
            found = next((p for p in policy_dirs if os.path.isfile(p)), None)
            if found is None:
                continue
            path = found
        with open(path) as source:
            summary = json.load(source)
        protocol = summary.get("protocol") or {}
        if summary.get("dense_update_minutes") is None and "dense_update_minutes" in protocol:
            summary["dense_update_minutes"] = protocol["dense_update_minutes"]
        if summary.get("window_minutes") is None and "window_minutes" in protocol:
            summary["window_minutes"] = protocol["window_minutes"]
        if "dataset" not in summary:
            summary["dataset"] = os.path.basename(root.rstrip("/"))
        summary["run_name"] = name
        rows.append(summary)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    rows = load_summaries(args.output_dir)
    if not rows:
        raise SystemExit(f"no summaries under {args.output_dir}")

    joint = next(r for r in rows if r["policy"] in JOINT_POLICIES)
    freeze = next((r for r in rows if r["policy"] == "freeze_all"), None)
    emb = next((r for r in rows if r["policy"] in EMB_NEVER_POLICIES), None)
    joint_hr = float(joint["sampled_hr@10"])
    freeze_hr = float(freeze["sampled_hr@10"]) if freeze else None

    table: List[Dict[str, Any]] = []
    for row in rows:
        hr = float(row["sampled_hr@10"])
        dense_minutes = row.get("dense_update_minutes")
        table.append(
            {
                "run_name": row["run_name"],
                "policy": row["policy"],
                "dense_update_windows": row.get("dense_update_windows"),
                "dense_update_minutes": dense_minutes,
                "sampled_hr@10": hr,
                "sampled_ndcg@10": row.get("sampled_ndcg@10"),
                "quality_retention_vs_joint": hr / joint_hr if joint_hr else None,
                "hr_gain_vs_freeze": (hr - freeze_hr) if freeze_hr is not None else None,
                "dense_drift_l2": row.get("dense_drift_l2"),
                "emb_drift_l2": row.get("emb_drift_l2"),
                "n_eval": row.get("n_eval"),
                "dense_active_windows": row.get("dense_active_windows"),
            }
        )

    def sort_key(item: Dict[str, Any]):
        minutes = item["dense_update_minutes"]
        if item["policy"] in EMB_NEVER_POLICIES:
            return (2, 10**18)
        if item["policy"] in JOINT_POLICIES:
            return (0, 0)
        if item["policy"] == "freeze_all":
            return (3, 10**18)
        return (1, int(minutes) if minutes is not None else 10**18)

    table.sort(key=sort_key)
    table_path = os.path.join(args.output_dir, "summary_table.json")
    with open(table_path, "w") as output:
        json.dump(table, output, indent=2)

    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    sweep = [
        item
        for item in table
        if item["policy"] in SWEEP_POLICIES and item["dense_update_minutes"] is not None
    ]
    emb_row = next((item for item in table if item["policy"] in EMB_NEVER_POLICIES), None)
    xs_min = [float(item["dense_update_minutes"]) for item in sweep]
    hrs = [item["sampled_hr@10"] for item in sweep]
    retains = [item["quality_retention_vs_joint"] for item in sweep]
    drifts = [item["dense_drift_l2"] for item in sweep]

    def format_period(minutes: float) -> str:
        minutes = float(minutes)
        if minutes < 60:
            return f"{int(minutes)}m"
        if minutes % 1440 == 0:
            return f"{int(minutes // 1440)}d"
        if minutes % 60 == 0:
            return f"{int(minutes // 60)}h"
        return f"{minutes:g}m"

    # Minute/hour sweeps keep minute ticks (5m/15m/30m/...); long horizons use days.
    use_days = bool(xs_min) and max(xs_min) >= 3 * 1440
    if use_days:
        xs = [m / 1440.0 for m in xs_min]
        xlabel = "Dense update period"
    else:
        xs = xs_min
        xlabel = "Dense update period"
    tick_values = xs
    tick_labels = [format_period(m) for m in xs_min]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    axes[0].plot(xs, hrs, marker="o", color="C2", label="emb + periodic dense")
    axes[0].axhline(joint_hr, color="C3", ls="--", label="joint (same cadence)")
    if emb_row is not None:
        axes[0].axhline(
            emb_row["sampled_hr@10"], color="C1", ls="--", label="emb only (dense never)"
        )
    if freeze_hr is not None:
        axes[0].axhline(freeze_hr, color="C0", ls=":", label="freeze_all")
    axes[0].set_xscale("log")
    axes[0].set_xticks(tick_values)
    axes[0].set_xticklabels(tick_labels, rotation=45, ha="right")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Sampled HR@10")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(xs, retains, marker="o", color="C2")
    axes[1].axhline(1.0, color="C3", ls="--", label="joint")
    if emb_row is not None:
        axes[1].axhline(
            emb_row["quality_retention_vs_joint"],
            color="C1",
            ls="--",
            label="emb never",
        )
    axes[1].set_xscale("log")
    axes[1].set_xticks(tick_values)
    axes[1].set_xticklabels(tick_labels, rotation=45, ha="right")
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("HR / joint")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(xs, drifts, marker="o", color="C2")
    axes[2].axhline(
        float(joint["dense_drift_l2"]), color="C3", ls="--", label="joint dense drift"
    )
    axes[2].set_xscale("log")
    axes[2].set_xticks(tick_values)
    axes[2].set_xticklabels(tick_labels, rotation=45, ha="right")
    axes[2].set_xlabel(xlabel)
    axes[2].set_ylabel("Dense drift L2")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f"Dense update period sweep — {joint.get('dataset', os.path.basename(args.output_dir))}"
    )
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "dense_period_sweep.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(table, indent=2))
    print(f"wrote {table_path}")
    print(f"plots -> {plot_dir}")


if __name__ == "__main__":
    main()
