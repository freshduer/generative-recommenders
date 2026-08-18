#!/usr/bin/env python3
"""Validate protocol invariants and report (not force) scientific outcomes."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List

import numpy as np


def load_results(root: str) -> List[Dict[str, Any]]:
    output = []
    for directory, subdirs, files in os.walk(root):
        if "INVALID_FOR_EMBEDDING_ONLY_MAIN_CLAIM.md" in files:
            subdirs[:] = []
            continue
        if "test_results.json" in files:
            path = os.path.join(directory, "test_results.json")
            with open(path) as handle:
                payload = json.load(handle)
            payload["_path"] = path
            output.append(payload)
    return output


def rows(result: Dict[str, Any], method: str) -> List[Dict[str, Any]]:
    return sorted(
        [row for row in result["aggregate"] if row["method"] == method],
        key=lambda row: int(row["interaction_index"]),
    )


def finite_mean(values: List[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    results = load_results(args.root)
    if not results:
        raise RuntimeError(f"no test_results.json under {args.root}")
    never = next(
        result
        for result in results
        if result["policy"]["name"] == "never"
        and bool(result.get("online_training_enabled", True))
    )
    control = next(
        (
            result
            for result in results
            if not bool(result.get("online_training_enabled", True))
        ),
        None,
    )

    stale = rows(never, "stale")
    attention = rows(never, "attention")
    oracle = rows(never, "oracle")
    hard_checks = {
        "dense_is_bit_identical": float(
            never.get("trainer_vs_serving_dense_l2", math.inf)
        )
        == 0.0,
        "fixed_cohort_complete": float(
            never.get("coverage", {}).get("completion_rate", 0.0)
        )
        == 1.0,
        "n_evaluable_observations_ge_100": int(
            never.get("coverage", {}).get("n_evaluable_observations", 0)
        )
        >= 100,
        "same_user_count_at_every_visit": len(
            {int(row["n_users"]) for row in stale}
        )
        == 1,
        "enough_visit_points": len(stale) >= 8,
    }

    stale_angles = [float(row["angle_deg_vs_oracle"]) for row in stale]
    attention_angles = [
        float(row["angle_deg_vs_oracle"]) for row in attention
    ]
    oracle_sampled = {
        int(row["interaction_index"]): float(
            row.get("sampled_ndcg10", np.nan)
        )
        for row in oracle
    }
    stale_sampled_gaps = [
        oracle_sampled[int(row["interaction_index"])]
        - float(row.get("sampled_ndcg10", np.nan))
        for row in stale
    ]
    attention_sampled_gaps = [
        oracle_sampled[int(row["interaction_index"])]
        - float(row.get("sampled_ndcg10", np.nan))
        for row in attention
    ]
    diagnostics = never.get("trend_diagnostics", {})
    scientific_checks = {
        "progressive_raw_angle_drift": bool(
            diagnostics.get("supports_progressive_angle_drift", False)
        ),
        "terminal_angle_above_initial": (
            stale_angles[-1] > stale_angles[0]
            if len(stale_angles) >= 2
            else False
        ),
        "attention_reduces_mean_angle": finite_mean(attention_angles)
        < finite_mean(stale_angles),
        "attention_reduces_sampled_ndcg_gap": finite_mean(
            attention_sampled_gaps
        )
        < finite_mean(stale_sampled_gaps),
    }
    control_summary: Dict[str, Any] = {"available": control is not None}
    if control is not None:
        control_angles = [
            float(row["angle_deg_vs_oracle"])
            for row in rows(control, "stale")
        ]
        control_summary.update(
            {
                "mean_angle_deg": finite_mean(control_angles),
                "max_angle_deg": max(control_angles),
                "updated_drift_exceeds_control": finite_mean(stale_angles)
                > finite_mean(control_angles),
            }
        )

    report = {
        "root": os.path.abspath(args.root),
        "hard_protocol_checks": hard_checks,
        "hard_protocol_valid": all(hard_checks.values()),
        "scientific_checks": scientific_checks,
        "scientific_hypothesis_supported": all(scientific_checks.values()),
        "control": control_summary,
        "mean_stale_angle_deg": finite_mean(stale_angles),
        "mean_attention_angle_deg": finite_mean(attention_angles),
        "mean_stale_sampled_ndcg_gap": finite_mean(stale_sampled_gaps),
        "mean_attention_sampled_ndcg_gap": finite_mean(
            attention_sampled_gaps
        ),
        "note": (
            "Hard failures invalidate the run. Scientific failures are retained "
            "and reported; plots must not be altered to manufacture monotonicity."
        ),
    }
    output = args.output or os.path.join(args.root, "validation.json")
    with open(output, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    if not report["hard_protocol_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
