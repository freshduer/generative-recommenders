#!/usr/bin/env python3
"""Combine policy runs and generate canonical KuaiRand stale-KV figures."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(root: str) -> List[Dict[str, Any]]:
    results = []
    for directory, subdirs, files in os.walk(root):
        if "INVALID_FOR_EMBEDDING_ONLY_MAIN_CLAIM.md" in files:
            subdirs[:] = []
            continue
        if "test_results.json" not in files:
            continue
        path = os.path.join(directory, "test_results.json")
        with open(path) as handle:
            payload = json.load(handle)
        payload["_path"] = path
        results.append(payload)
    if not results:
        raise RuntimeError(f"no test_results.json under {root}")
    return results


def method_rows(result: Mapping[str, Any], method: str) -> List[Dict[str, Any]]:
    return sorted(
        [
            row
            for row in result["aggregate"]
            if row["method"] == method
        ],
        key=lambda row: row["interaction_index"],
    )


def plot_with_ci(ax, rows, metric: str, label: str) -> None:
    if not rows or metric not in rows[0]:
        return
    x = np.asarray([row["interaction_index"] for row in rows])
    y = np.asarray([row[metric] for row in rows])
    ax.plot(x, y, marker="o", ms=3, label=label)
    ci_name = f"{metric}_ci95"
    if ci_name in rows[0]:
        ci = np.asarray([row[ci_name] for row in rows])
        ax.fill_between(x, ci[:, 0], ci[:, 1], alpha=0.15)


def policy_label(result: Mapping[str, Any]) -> str:
    if not bool(result.get("online_training_enabled", True)):
        return "no-update-control"
    policy = result["policy"]
    if policy["name"] == "periodic":
        return f"periodic-{policy['periodic_cohorts'] * policy['cohort_size']}"
    if policy["name"] == "threshold":
        return f"threshold-{policy['staleness_threshold']:g}"
    return "never"


def summarize_policies(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def finite_mean(rows: List[Dict[str, Any]], metric: str) -> float:
        values = np.asarray(
            [row.get(metric, np.nan) for row in rows], dtype=np.float64
        )
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else float("nan")

    output = []
    for result in results:
        served = method_rows(result, "policy_served")
        if not served:
            continue
        ndcg = finite_mean(served, "ndcg10")
        sampled_ndcg = finite_mean(served, "sampled_ndcg10")
        fidelity = finite_mean(served, "fidelity_ndcg10_vs_oracle")
        angle = finite_mean(served, "angle_deg_vs_oracle")
        latency = result.get("latency", {})
        full_ms = latency.get("full_recompute_ms", {}).get("median")
        amortized = latency.get("amortized_policy_ms")
        output.append(
            {
                "label": policy_label(result),
                "policy": result["policy"],
                "mean_ndcg10": ndcg,
                "mean_sampled_ndcg10": sampled_ndcg,
                "mean_fidelity_ndcg10": fidelity,
                "mean_angle_deg": angle,
                "rebuild_rate": float(result.get("rebuild_rate", 0.0)),
                "amortized_ms": amortized,
                "full_recompute_ms": full_ms,
                "speedup_vs_full": (
                    full_ms / amortized
                    if full_ms is not None
                    and amortized is not None
                    and amortized > 0
                    else None
                ),
                "path": result["_path"],
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.root, "analysis")
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    results = load_results(args.root)
    never = next(
        (
            result
            for result in results
            if result["policy"]["name"] == "never"
            and bool(result.get("online_training_enabled", True))
        ),
        results[0],
    )
    no_update = next(
        (
            result
            for result in results
            if not bool(result.get("online_training_enabled", True))
        ),
        None,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4))
    for method in ["stale", "attention", "oracle"]:
        rows = method_rows(never, method)
        plot_with_ci(
            axes[0], rows, "angle_deg_vs_oracle", method
        )
        plot_with_ci(axes[1], rows, "ndcg10", method)
        plot_with_ci(axes[2], rows, "sampled_ndcg10", method)
    if no_update is not None:
        control_rows = method_rows(no_update, "stale")
        for axis, metric in zip(
            axes,
            ["angle_deg_vs_oracle", "ndcg10", "sampled_ndcg10"],
        ):
            if control_rows:
                x = [row["interaction_index"] for row in control_rows]
                y = [row.get(metric, np.nan) for row in control_rows]
                axis.plot(x, y, "k--", alpha=0.7, label="no-update control")
    axes[0].set_ylabel("Angle to full-recompute oracle (degrees)")
    axes[1].set_ylabel("Full-catalog next-click NDCG@10")
    axes[2].set_ylabel("1000-candidate sampled NDCG@10")
    for axis in axes:
        axis.set_xlabel("Cumulative positive clicks")
        axis.grid(True, alpha=0.3)
        axis.legend()
    cohort_size = int(never["policy"].get("cohort_size", 0))
    fig.suptitle(
        f"KuaiRand-1K embedding-only frozen-KV drift "
        f"({cohort_size}-click observations)"
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(plot_dir, "01_drift_and_real_accuracy.png"), dpi=180
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for method in [
        "attention",
        "attention_no_recency",
        "mlp",
        "uniform",
        "fixed_decay",
    ]:
        rows = method_rows(never, method)
        plot_with_ci(
            axes[0], rows, "angle_deg_vs_oracle", method
        )
        plot_with_ci(
            axes[1], rows, "fidelity_ndcg10_vs_oracle", method
        )
    axes[0].set_ylabel("Angle to oracle (degrees)")
    axes[1].set_ylabel("Oracle-referenced NDCG@10")
    for axis in axes:
        axis.set_xlabel("Cumulative positive clicks")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.suptitle("Delta-embedding correction ablations")
    fig.tight_layout()
    fig.savefig(
        os.path.join(plot_dir, "02_attention_ablation.png"), dpi=180
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for result in sorted(results, key=policy_label):
        rows = method_rows(result, "policy_served")
        if not rows:
            continue
        ax.plot(
            [row["interaction_index"] for row in rows],
            [row["angle_deg_vs_oracle"] for row in rows],
            marker="o",
            ms=3,
            label=policy_label(result),
        )
    ax.set_xlabel("Cumulative positive clicks")
    ax.set_ylabel("Served angle to oracle (degrees)")
    ax.set_title("Accumulate → correct/rebuild → reset cycles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_rebuild_cycles.png"), dpi=180)
    plt.close(fig)

    policy_summary = summarize_policies(results)
    valid = [
        row
        for row in policy_summary
        if row["speedup_vs_full"] is not None
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for row in valid:
        axes[0].scatter(
            row["speedup_vs_full"], row["mean_sampled_ndcg10"], s=55
        )
        axes[0].annotate(
            row["label"],
            (row["speedup_vs_full"], row["mean_sampled_ndcg10"]),
            fontsize=8,
        )
        axes[1].scatter(
            row["rebuild_rate"], row["mean_fidelity_ndcg10"], s=55
        )
        axes[1].annotate(
            row["label"],
            (row["rebuild_rate"], row["mean_fidelity_ndcg10"]),
            fontsize=8,
        )
    axes[0].set_xlabel("Amortized speedup vs full recompute")
    axes[0].set_ylabel("1000-candidate sampled NDCG@10")
    axes[1].set_xlabel("KV rebuild rate")
    axes[1].set_ylabel("Oracle-referenced NDCG@10")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.suptitle("Rebuild frequency, accuracy, and serving speed")
    fig.tight_layout()
    fig.savefig(
        os.path.join(plot_dir, "04_speed_accuracy_pareto.png"), dpi=180
    )
    plt.close(fig)

    attention_rows = []
    for result in results:
        path = os.path.join(os.path.dirname(result["_path"]), "per_observation.jsonl")
        if not os.path.isfile(path):
            continue
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                if row["method"] == "attention":
                    attention_rows.append(row)
    if attention_rows:
        by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for row in attention_rows:
            by_index[int(row["interaction_index"])].append(row)
        x = sorted(by_index)
        recent = [
            np.mean(
                [r["attention_recent_quarter_mass"] for r in by_index[index]]
            )
            for index in x
        ]
        oldest = [
            np.mean(
                [r["attention_oldest_quarter_mass"] for r in by_index[index]]
            )
            for index in x
        ]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.plot(x, recent, "o-", label="recent quarter")
        ax.plot(x, oldest, "o-", label="oldest quarter")
        ax.axhline(0.25, color="gray", linestyle=":", label="uniform")
        ax.set_xlabel("Cumulative positive clicks")
        ax.set_ylabel("Attention mass")
        ax.set_title("Does the learned correction emphasize recent items?")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "05_attention_by_recency.png"), dpi=180
        )
        plt.close(fig)

    summary = {
        "root": os.path.abspath(args.root),
        "n_policy_runs": len(results),
        "policies": policy_summary,
        "never_trend_diagnostics": never.get("trend_diagnostics", {}),
        "coverage": never.get("coverage", {}),
        "trainer_vs_serving_dense_l2": never.get(
            "trainer_vs_serving_dense_l2"
        ),
        "interpretation": (
            "Local fluctuations are expected. Progressive drift is supported only "
            "when the reported slope and Spearman diagnostics are positive; fixed "
            "windows or rebuilds may plateau/reset."
        ),
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

