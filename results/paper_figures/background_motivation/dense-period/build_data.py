#!/usr/bin/env python3
"""Dump dense-update-period NDCG retention curves."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
KEEP = {5.0, 15.0, 30.0, 60.0, 120.0, 240.0, 360.0, 720.0, 1440.0}
DATASETS = (
    ("kuairec", "KuaiRec"),
    ("kuairand", "KuaiRand-27K"),
    ("recflow", "RecFlow"),
)


def load_table(dataset: str) -> Optional[List[Dict[str, Any]]]:
    path = os.path.join(
        REPO,
        "results/dense_timescale_ablation/dense_period_sweep",
        dataset,
        "summary_table.json",
    )
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def curve(table: List[Dict[str, Any]]) -> Dict[str, Any]:
    freeze = next(row["sampled_ndcg@10"] for row in table if row["run_name"] == "freeze_all")
    joint = next(row["sampled_ndcg@10"] for row in table if row["run_name"] == "joint")
    emb = next(row["sampled_ndcg@10"] for row in table if row["run_name"] == "emb_never")
    denom = float(joint) - float(freeze)
    if denom <= 0:
        raise RuntimeError("joint NDCG does not exceed freeze")
    by_min: Dict[float, float] = {}
    for row in table:
        minutes = row.get("dense_update_minutes")
        if minutes is None or float(minutes) not in KEEP:
            continue
        if row["run_name"] == "joint":
            continue
        by_min[float(minutes)] = (float(row["sampled_ndcg@10"]) - float(freeze)) / denom
    if 5.0 not in by_min:
        by_min[5.0] = 1.0
    minutes = sorted(by_min)
    return {
        "hours": [m / 60.0 for m in minutes],
        "retention": [by_min[m] for m in minutes],
        "never": (float(emb) - float(freeze)) / denom,
    }


def main() -> str:
    series: List[Dict[str, Any]] = []
    for key, label in DATASETS:
        table = load_table(key)
        if table is None:
            print(f"skip {key}: no summary_table.json")
            continue
        item = curve(table)
        item["key"] = key
        item["label"] = label
        series.append(item)
    if not series:
        raise RuntimeError("no dense-period summaries")
    payload = {"never_hours": 48.0, "series": series}
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
