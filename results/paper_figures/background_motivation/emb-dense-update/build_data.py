#!/usr/bin/env python3
"""Dump plotted series for the emb vs dense update hero figure."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
METRIC = "sampled_ndcg@10"

DATASETS: List[Dict[str, Any]] = [
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "root": "results/dense_timescale_ablation/dense_period_sweep/kuairand",
        "policies": {
            "frozen": "freeze_all/freeze_all",
            "emb": "emb_never/emb_5m",
            "d60": "dense_M060/emb_5m_dense_1h",
            "d240": "dense_M240/emb_5m_dense_1h",
        },
        "min_n": 40,
        "skip_h": 0.0,
        "max_h": 50.0,
        "roll": 24,
    },
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "root": "results/dense_timescale_ablation/dense_period_sweep/kuairec",
        "policies": {
            "frozen": "freeze_all/freeze_all",
            "emb": "emb_never/emb_micro",
            "d60": "dense_K012/emb_micro_dense_macro",
            "d240": "dense_K048/emb_micro_dense_macro",
        },
        "min_n": 40,
        "skip_h": 0.0,
        "max_h": 26.0,
        "roll": 5,
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "root": "results/dense_timescale_ablation/dense_period_sweep/recflow",
        "policies": {
            "frozen": "freeze_all/freeze_all",
            "emb": "emb_never/emb_micro",
            "d60": "dense_K012/emb_micro_dense_macro",
            "d240": "dense_K048/emb_micro_dense_macro",
        },
        "min_n": 40,
        "skip_h": 0.0,
        "max_h": 25.0,
        "roll": 21,
    },
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def hour_of(row: Mapping[str, Any]) -> float:
    if "elapsed_time_hours" in row:
        return float(row["elapsed_time_hours"])
    return float(row["elapsed_hours"])


def trailing_mean(values: np.ndarray, width: int) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    for i in range(len(values)):
        lo = max(0, i - width + 1)
        out[i] = float(np.mean(values[lo : i + 1]))
    return out


def aligned_from_start(
    root: str,
    policies: Mapping[str, str],
    min_n: int,
    skip_h: float,
    max_h: float,
    roll: int,
) -> Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    tables: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for name, folder in policies.items():
        path = os.path.join(REPO, root, folder, "window_metrics.jsonl")
        if not os.path.isfile(path):
            return None
        tables[name] = {int(row["window_index"]): row for row in load_jsonl(path)}
    base = tables["emb"]
    hours: List[float] = []
    series: Dict[str, List[float]] = {name: [] for name in policies}
    for wid in sorted(base):
        if any(wid not in tables[name] for name in policies):
            continue
        n_vals = [float(tables[name][wid].get("n_eval") or 0) for name in policies]
        hour = hour_of(base[wid])
        emb_val = float(tables["emb"][wid][METRIC])
        if min(n_vals) < min_n or hour < skip_h or hour > max_h or emb_val <= 0:
            continue
        hours.append(hour)
        for name in policies:
            series[name].append(float(tables[name][wid][METRIC]) / emb_val)
    if len(hours) < 8:
        return None
    # First aligned window is eval-before-update: all policies share one score.
    for name in series:
        series[name][0] = 1.0
    x = np.asarray(hours, dtype=np.float64)
    return x, {
        name: trailing_mean(np.asarray(vals), roll) for name, vals in series.items()
    }


def main() -> str:
    panels: List[Dict[str, Any]] = []
    for spec in DATASETS:
        packed = aligned_from_start(
            spec["root"],
            spec["policies"],
            spec["min_n"],
            spec["skip_h"],
            spec["max_h"],
            spec["roll"],
        )
        if packed is None:
            print(f"placeholder {spec['key']}: no aligned window metrics yet")
            panels.append(
                {
                    "key": spec["key"],
                    "label": spec["label"],
                    "xmax": spec["max_h"],
                    "placeholder": True,
                    "hours": [],
                    "series": {},
                }
            )
            continue
        hours, series = packed
        hours = hours - hours[0]
        panels.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "xmax": spec["max_h"],
                "placeholder": False,
                "hours": hours.tolist(),
                "series": {name: values.tolist() for name, values in series.items()},
            }
        )
    if not panels:
        raise RuntimeError("no datasets for emb-dense-update")
    payload = {
        "metric": METRIC,
        "normalization": "each window / stream-emb NDCG at that window",
        "panels": panels,
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
