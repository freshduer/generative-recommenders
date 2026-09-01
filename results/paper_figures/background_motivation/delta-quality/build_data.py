#!/usr/bin/env python3
"""Dump embedding-Δ → angle and angle → ranking-fidelity for paper datasets."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
VISIT_BOXES = (1, 8, 16, 32, 64, 128, 200)
FIDELITY_VISITS = range(1, 201)
ROLL = 7
KUAIREC_DELTA_EDGES = (0.0, 0.03, 0.05, 0.08, 0.11, 0.14, 0.17, 0.21)

DATASETS: List[Dict[str, Any]] = [
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "drift_json": "results/kuairec_embedding_only_kv/adaptive_recompute/gap_vs_embedding_drift.json",
        "quality_json": "results/kuairec_embedding_only_kv/serving_cost_sidecar_v2/summary.json",
        "walk_cache": "results/kuairec_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v136_shared/walk_cache.pt",
        "per_visit": "results/kuairec_embedding_only_kv/delta_quality_walk/per_visit.jsonl",
    },
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "drift_json": "results/kuairand27k_embedding_only_kv/adaptive_recompute/gap_vs_embedding_drift.json",
        "quality_json": "results/kuairand27k_embedding_only_kv/serving_cost_sidecar_v2/summary.json",
        "walk_cache": "results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        "per_visit": "results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/per_visit.jsonl",
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "drift_json": "results/recflow_embedding_only_kv/adaptive_recompute/gap_vs_embedding_drift.json",
        "quality_json": "results/recflow_embedding_only_kv/serving_cost_sidecar_v2/summary.json",
        "walk_cache": "results/recflow_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        "per_visit": "results/recflow_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/per_visit.jsonl",
    },
]


def repo_path(rel: str) -> str:
    return os.path.join(REPO, rel)


def rolling(values: np.ndarray, width: int) -> List[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - width + 1)
        out.append(float(np.mean(values[lo : i + 1])))
    return out


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def delta_from_drift_json(path: str) -> Optional[Dict[str, List[float]]]:
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        drift = json.load(handle)["delta_at_fixed_visit"]
    visits = [v for v in VISIT_BOXES if str(v) in drift]
    if not visits:
        return None
    return {
        "delta": [float(drift[str(v)]["mean"]) for v in visits],
        "angle": [float(drift[str(v)]["stale_angle"]["mean"]) for v in visits],
        "p25": [float(drift[str(v)]["stale_angle"]["p25"]) for v in visits],
        "p75": [float(drift[str(v)]["stale_angle"]["p75"]) for v in visits],
    }


def _stale_angles(data: Mapping[str, torch.Tensor]) -> np.ndarray:
    stale = data["u_stale"].float()
    oracle = data["u_oracle"].float()
    stale = stale / stale.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    oracle = oracle / oracle.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosine = (stale * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine)).numpy().astype(np.float64)


def _mean_delta(data: Mapping[str, torch.Tensor]) -> np.ndarray:
    delta = data["delta"].float()
    lengths = data["lengths"].long()
    valid = (torch.arange(delta.shape[1]).view(1, -1) < lengths.view(-1, 1)).float()
    return (
        (delta.norm(dim=-1) * valid).sum(dim=1) / lengths.float().clamp_min(1.0)
    ).numpy().astype(np.float64)


def _visit_boxes(visits: np.ndarray) -> List[int]:
    present = {int(v) for v in np.unique(visits)}
    keys = [v for v in VISIT_BOXES if v in present]
    last = max(present) if present else 0
    if last and last not in keys:
        keys.append(last)
    return keys


def pack_delta(visits: np.ndarray, mean_delta: np.ndarray, angle: np.ndarray) -> Optional[Dict[str, List[float]]]:
    xs: List[float] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    for visit in _visit_boxes(visits):
        mask = visits == int(visit)
        if not np.any(mask):
            continue
        values = mean_delta[mask]
        angles = angle[mask]
        xs.append(float(values.mean()))
        ys.append(float(angles.mean()))
        lo.append(percentile(angles, 25))
        hi.append(percentile(angles, 75))
    if not xs:
        return None
    return {"delta": xs, "angle": ys, "p25": lo, "p75": hi}


def prepend_delta_origin(series: Dict[str, List[float]]) -> Dict[str, List[float]]:
    if series["delta"] and series["delta"][0] <= 1e-6:
        return series
    return {
        "delta": [0.0] + series["delta"],
        "angle": [0.0] + series["angle"],
        "p25": [0.0] + series["p25"],
        "p75": [0.0] + series["p75"],
    }


def prepend_fid_origin(series: Dict[str, List[float]]) -> Dict[str, List[float]]:
    if series["angle"] and series["angle"][0] <= 1e-6:
        return series
    return {"angle": [0.0] + series["angle"], "ndcg50": [1.0] + series["ndcg50"]}


def pack_delta_by_bins(
    mean_delta: np.ndarray,
    angle: np.ndarray,
    edges: Sequence[float],
) -> Optional[Dict[str, List[float]]]:
    xs: List[float] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (mean_delta >= left) & (
            mean_delta <= right if right == edges[-1] else mean_delta < right
        )
        if int(mask.sum()) < 20:
            continue
        xs.append(float(mean_delta[mask].mean()))
        ys.append(float(angle[mask].mean()))
        lo.append(percentile(angle[mask], 25))
        hi.append(percentile(angle[mask], 75))
    if not xs:
        return None
    return {"delta": xs, "angle": ys, "p25": lo, "p75": hi}


def pack_fidelity(visits: np.ndarray, angle: np.ndarray, fid: np.ndarray) -> Optional[Dict[str, List[float]]]:
    grouped: Dict[int, List[tuple]] = defaultdict(list)
    for visit, ang, value in zip(visits.tolist(), angle.tolist(), fid.tolist()):
        if int(visit) < 1:
            continue
        grouped[int(visit)].append((float(ang), float(value)))
    if not grouped:
        return None
    keys = sorted(grouped)
    ang = np.array([float(np.mean([p[0] for p in grouped[v]])) for v in keys])
    ys = np.array([float(np.mean([p[1] for p in grouped[v]])) for v in keys])
    order = np.argsort(ang)
    return {"angle": ang[order].tolist(), "ndcg50": rolling(ys[order], ROLL)}


def from_walk_cache(path: str) -> tuple[Optional[Dict[str, List[float]]], Optional[Dict[str, List[float]]]]:
    if not os.path.isfile(path):
        return None, None
    print(f"loading walk cache {path}", flush=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    data = cache["eval_data"]
    rank = cache.get("eval_rank") or []
    visits = data["interaction_indices"].numpy().astype(np.int64)
    angle = _stale_angles(data)
    mean_delta = _mean_delta(data)
    delta = pack_delta(visits, mean_delta, angle)
    fid = None
    if rank and len(rank) == int(visits.shape[0]):
        values = np.array([float(row["stale_fidelity_ndcg50"]) for row in rank], dtype=np.float64)
        fid = pack_fidelity(visits, angle, values)
    del cache, data
    return delta, fid


def fidelity_from_quality_json(path: str) -> Optional[Dict[str, List[float]]]:
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        quality = json.load(handle)["quality"]["by_visit"]
    visits = [v for v in FIDELITY_VISITS if str(v) in quality]
    if not visits:
        return None
    ang = np.array([float(quality[str(v)]["stale_angle_deg"]) for v in visits])
    fid = np.array([float(quality[str(v)]["stale_fidelity_ndcg50"]) for v in visits])
    order = np.argsort(ang)
    return {
        "angle": ang[order].tolist(),
        "ndcg50": rolling(fid[order], ROLL),
    }


def fidelity_from_per_visit(path: str) -> Optional[Dict[str, List[float]]]:
    if not os.path.isfile(path):
        return None
    grouped: Dict[int, List[tuple]] = defaultdict(list)
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("mode") != "sidecar_v2_eval":
                continue
            grouped[int(row["visit"])].append(
                (float(row["stale_angle_deg"]), float(row["stale_fidelity_ndcg50"]))
            )
    visits = [v for v in FIDELITY_VISITS if v in grouped]
    if not visits:
        return None
    ang = np.array([float(np.mean([p[0] for p in grouped[v]])) for v in visits])
    fid = np.array([float(np.mean([p[1] for p in grouped[v]])) for v in visits])
    order = np.argsort(ang)
    return {
        "angle": ang[order].tolist(),
        "ndcg50": rolling(fid[order], ROLL),
    }


def from_delta_quality_jsonl(
    path: str,
) -> tuple[Optional[Dict[str, List[float]]], Optional[Dict[str, List[float]]]]:
    if not os.path.isfile(path):
        return None, None
    rows: List[Dict[str, Any]] = []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if "mean_delta" not in row:
                continue
            rows.append(row)
    if not rows:
        return None, None
    visits = np.array([int(row["visit"]) for row in rows], dtype=np.int64)
    mean_delta = np.array([float(row["mean_delta"]) for row in rows], dtype=np.float64)
    angle = np.array([float(row["stale_angle_deg"]) for row in rows], dtype=np.float64)
    fid_vals = np.array(
        [float(row["stale_fidelity_ndcg50"]) for row in rows], dtype=np.float64
    )
    delta = pack_delta_by_bins(mean_delta, angle, KUAIREC_DELTA_EDGES)
    return delta, pack_fidelity(visits, angle, fid_vals)


def extract_dataset(spec: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    delta = delta_from_drift_json(repo_path(spec["drift_json"]))
    fid = fidelity_from_quality_json(repo_path(spec["quality_json"]))
    if fid is None:
        fid = fidelity_from_per_visit(repo_path(spec["per_visit"]))
    if delta is None or fid is None:
        jsonl_delta, jsonl_fid = from_delta_quality_jsonl(repo_path(spec["per_visit"]))
        if delta is None:
            delta = jsonl_delta
        if fid is None:
            fid = jsonl_fid
    if delta is None or fid is None:
        cache_delta, cache_fid = from_walk_cache(repo_path(spec["walk_cache"]))
        if delta is None:
            delta = cache_delta
        if fid is None:
            fid = cache_fid
    if delta is None or fid is None:
        missing = []
        if delta is None:
            missing.append("delta")
        if fid is None:
            missing.append("fidelity")
        print(f"skip {spec['key']}: missing {', '.join(missing)}", flush=True)
        return None
    delta = prepend_delta_origin(delta)
    fid = prepend_fid_origin(fid)
    print(f"ok {spec['key']}: delta_pts={len(delta['delta'])} fid_pts={len(fid['angle'])}", flush=True)
    return {
        "key": spec["key"],
        "label": spec["label"],
        "delta": delta,
        "fidelity": fid,
    }


def main() -> str:
    series: List[Dict[str, Any]] = []
    for spec in DATASETS:
        item = extract_dataset(spec)
        if item is not None:
            series.append(item)
    if not series:
        raise RuntimeError("no datasets for delta-quality")
    payload = {"series": series}
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
