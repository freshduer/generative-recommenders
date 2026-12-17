#!/usr/bin/env python3
"""Dump per-sample (embedding Δ, stale angle) for ridge plots."""

from __future__ import annotations

import gc
import json
import os
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(HERE, "ridge_samples.npz")

SOURCES = [
    {
        "key": "kuairec",
        "jsonl": "results/kuairec_embedding_only_kv/delta_quality_walk/per_visit.jsonl",
        "walk_cache": "",
    },
    {
        "key": "kuairand",
        "jsonl": "",
        "walk_cache": (
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    },
    {
        "key": "recflow",
        "jsonl": "",
        "walk_cache": (
            "results/recflow_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    },
]


def repo_path(rel: str) -> str:
    return os.path.join(REPO, rel)


def field(data: Any, name: str) -> torch.Tensor:
    if isinstance(data, Mapping):
        return data[name]
    return getattr(data, name)


def stale_angles(data: Any) -> np.ndarray:
    stale = field(data, "u_stale").float()
    oracle = field(data, "u_oracle").float()
    stale = stale / stale.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    oracle = oracle / oracle.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosine = (stale * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine)).cpu().numpy().astype(np.float64)


def mean_delta(data: Any) -> np.ndarray:
    delta = field(data, "delta").float()
    lengths = field(data, "lengths").long()
    valid = (torch.arange(delta.shape[1]).view(1, -1) < lengths.view(-1, 1)).float()
    return (
        (delta.norm(dim=-1) * valid).sum(dim=1) / lengths.float().clamp_min(1.0)
    ).cpu().numpy().astype(np.float64)


def from_jsonl(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not os.path.isfile(path):
        return None
    deltas = []
    angles = []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if "mean_delta" not in row or "stale_angle_deg" not in row:
                continue
            deltas.append(float(row["mean_delta"]))
            angles.append(float(row["stale_angle_deg"]))
    if not deltas:
        return None
    return np.asarray(deltas, dtype=np.float64), np.asarray(angles, dtype=np.float64)


def from_walk_cache(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not os.path.isfile(path):
        return None
    print(f"loading {path}", flush=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    data = cache["eval_data"]
    del cache
    delta = mean_delta(data)
    angle = stale_angles(data)
    del data
    gc.collect()
    return delta, angle


def main() -> str:
    payload: dict[str, np.ndarray] = {}
    for spec in SOURCES:
        key = spec["key"]
        pair = None
        if spec["jsonl"]:
            pair = from_jsonl(repo_path(spec["jsonl"]))
        if pair is None and spec["walk_cache"]:
            pair = from_walk_cache(repo_path(spec["walk_cache"]))
        if pair is None:
            raise RuntimeError(f"no ridge samples for {key}")
        delta, angle = pair
        finite = np.isfinite(delta) & np.isfinite(angle) & (delta >= 0.0) & (angle >= 0.0)
        delta = delta[finite]
        angle = angle[finite]
        payload[f"{key}_delta"] = delta
        payload[f"{key}_angle"] = angle
        print(
            f"ok {key}: n={delta.size} delta=[{delta.min():.4f},{delta.max():.4f}] "
            f"angle=[{angle.min():.3f},{angle.max():.3f}]",
            flush=True,
        )
    np.savez_compressed(OUT, **payload)
    print(OUT, flush=True)
    return OUT


if __name__ == "__main__":
    main()
