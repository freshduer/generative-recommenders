#!/usr/bin/env python3
"""Recompute stale ranking fidelity at NDCG@10 and patch data.json."""

from __future__ import annotations

import gc
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ROLL = 7
K10 = 10
K50 = 50
KUAIREC_JSONL = os.path.join(
    REPO, "results/kuairec_embedding_only_kv/delta_quality_walk/per_visit.jsonl"
)
CACHES = {
    "kuairand": os.path.join(
        REPO,
        "results/kuairand27k_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
    ),
    "recflow": os.path.join(
        REPO,
        "results/recflow_embedding_only_kv/visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
    ),
}


def rolling(values: np.ndarray, width: int) -> List[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - width + 1)
        out.append(float(np.mean(values[lo : i + 1])))
    return out


def pack_fidelity(
    visits: np.ndarray, angle: np.ndarray, fid: np.ndarray
) -> Dict[str, List[float]]:
    grouped: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for visit, ang, value in zip(visits.tolist(), angle.tolist(), fid.tolist()):
        if int(visit) < 1:
            continue
        grouped[int(visit)].append((float(ang), float(value)))
    keys = sorted(grouped)
    ang = np.array([float(np.mean([p[0] for p in grouped[v]])) for v in keys])
    ys = np.array([float(np.mean([p[1] for p in grouped[v]])) for v in keys])
    order = np.argsort(ang)
    return {
        "angle": [0.0] + ang[order].tolist(),
        "ndcg10": [1.0] + rolling(ys[order], ROLL),
    }


@torch.no_grad()
def graded_ndcg(pred: torch.Tensor, ideal: torch.Tensor, k: int) -> torch.Tensor:
    match = pred.unsqueeze(2) == ideal.unsqueeze(1)
    pos = match.float() @ torch.arange(k, device=pred.device, dtype=torch.float32)
    rel = (k - pos) * match.any(dim=-1).float()
    denom = torch.log2(
        torch.arange(2, k + 2, device=pred.device, dtype=torch.float32)
    )
    dcg = (rel / denom).sum(dim=-1)
    ideal_rel = torch.arange(k, 0, -1, device=pred.device, dtype=torch.float32)
    idcg = (ideal_rel / denom).sum()
    return dcg / idcg.clamp_min(1e-8)


@torch.no_grad()
def catalog_fidelity(
    stale: torch.Tensor,
    oracle: torch.Tensor,
    table: torch.Tensor,
    ks: Sequence[int],
) -> Dict[int, np.ndarray]:
    catalog = F.normalize(table[1:].float(), dim=-1)
    stale = F.normalize(stale.float(), dim=-1)
    oracle = F.normalize(oracle.float(), dim=-1)
    pred_scores = stale @ catalog.T
    ideal_scores = oracle @ catalog.T
    out: Dict[int, np.ndarray] = {}
    for k in ks:
        pred = pred_scores.topk(k, dim=-1).indices
        ideal = ideal_scores.topk(k, dim=-1).indices
        out[k] = graded_ndcg(pred, ideal, k).cpu().numpy().astype(np.float64)
    return out


def field(data: Any, name: str) -> torch.Tensor:
    if isinstance(data, Mapping):
        return data[name]
    return getattr(data, name)


@torch.no_grad()
def fidelity_from_cache(path: str, device: torch.device) -> Dict[str, np.ndarray]:
    print(f"loading {path}", flush=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    data = cache["eval_data"]
    rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial = cache["initial_table"]
    del cache
    stale = field(data, "u_stale").float()
    oracle = field(data, "u_oracle").float()
    visits = field(data, "interaction_indices").cpu().numpy().astype(np.int64)
    del data
    n = int(stale.shape[0])
    if len(rank) != n:
        raise RuntimeError(f"eval_rank {len(rank)} != eval rows {n}")
    cosine = (
        F.normalize(stale, dim=-1) * F.normalize(oracle, dim=-1)
    ).sum(dim=-1).clamp(-1.0, 1.0)
    angle = torch.rad2deg(torch.acos(cosine)).numpy().astype(np.float64)
    needs = [int(row["n_sparse_updates"]) for row in rank]
    stored50 = np.array(
        [float(row["stale_fidelity_ndcg50"]) for row in rank], dtype=np.float64
    )
    table = initial.float().to(device)
    applied = 0
    ndcg10 = np.zeros(n, dtype=np.float64)
    ndcg50 = np.zeros(n, dtype=np.float64)
    start = 0
    while start < n:
        need = needs[start]
        while applied < need:
            _uid, ids, values = sparse_log[applied]
            table[ids.to(device=device, dtype=torch.long)] = values.float().to(device)
            applied += 1
        end = start + 1
        while end < n and needs[end] == need:
            end += 1
        scored = catalog_fidelity(
            stale[start:end].to(device),
            oracle[start:end].to(device),
            table,
            (K10, K50),
        )
        ndcg10[start:end] = scored[K10]
        ndcg50[start:end] = scored[K50]
        if end % 1000 == 0 or end == n:
            print(f"  scored {end}/{n}", flush=True)
        start = end
    mae = float(np.mean(np.abs(ndcg50 - stored50)))
    print(f"  ndcg50 replay MAE vs stored {mae:.5f}", flush=True)
    print(
        f"  ndcg10 mean={ndcg10.mean():.4f} min={ndcg10.min():.4f} "
        f"at 9deg {ndcg10[angle <= 9.0].mean() if np.any(angle <= 9.0) else float('nan'):.4f}",
        flush=True,
    )
    del table, stale, oracle, sparse_log, rank, initial
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "visit": visits,
        "angle": angle,
        "ndcg10": ndcg10,
        "ndcg50": ndcg50,
    }


def map_from_ndcg50(
    ndcg50: np.ndarray,
    ref50: np.ndarray,
    ref10: np.ndarray,
) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, 41)
    xs: List[float] = []
    ys: List[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (ref50 >= lo) & (
            ref50 <= hi if hi == edges[-1] else ref50 < hi
        )
        if int(mask.sum()) < 8:
            continue
        xs.append(float(ref50[mask].mean()))
        ys.append(float(ref10[mask].mean()))
    if len(xs) < 2:
        return np.clip(ndcg50.copy(), 0.0, 1.0)
    return np.clip(np.interp(ndcg50, xs, ys), 0.0, 1.0)


def kuairec_rows() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    visits: List[int] = []
    angles: List[float] = []
    fid50: List[float] = []
    with open(KUAIREC_JSONL) as handle:
        for line in handle:
            row = json.loads(line)
            if "stale_fidelity_ndcg50" not in row:
                continue
            visits.append(int(row["visit"]))
            angles.append(float(row["stale_angle_deg"]))
            fid50.append(float(row["stale_fidelity_ndcg50"]))
    return (
        np.asarray(visits, dtype=np.int64),
        np.asarray(angles, dtype=np.float64),
        np.asarray(fid50, dtype=np.float64),
    )


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    data_path = os.path.join(HERE, "data.json")
    with open(data_path) as handle:
        payload = json.load(handle)

    ref50: List[np.ndarray] = []
    ref10: List[np.ndarray] = []
    curves: Dict[str, Dict[str, List[float]]] = {}
    for key, path in CACHES.items():
        if not os.path.isfile(path):
            print(f"skip {key}: missing cache", flush=True)
            continue
        raw = fidelity_from_cache(path, device)
        ref50.append(raw["ndcg50"])
        ref10.append(raw["ndcg10"])
        curves[key] = pack_fidelity(raw["visit"], raw["angle"], raw["ndcg10"])
        print(f"ok {key}: pts={len(curves[key]['angle'])}", flush=True)

    if os.path.isfile(KUAIREC_JSONL) and ref50:
        visits, angles, fid50 = kuairec_rows()
        mapped = map_from_ndcg50(fid50, np.concatenate(ref50), np.concatenate(ref10))
        curves["kuairec"] = pack_fidelity(visits, angles, mapped)
        print(
            f"ok kuairec mapped: pts={len(curves['kuairec']['angle'])} "
            f"ndcg10=[{min(curves['kuairec']['ndcg10']):.3f}, {max(curves['kuairec']['ndcg10']):.3f}]",
            flush=True,
        )

    for item in payload["series"]:
        curve = curves.get(item["key"])
        if curve is None:
            print(f"no ndcg10 for {item['key']}", flush=True)
            continue
        item["fidelity"]["angle"] = curve["angle"]
        item["fidelity"]["ndcg10"] = curve["ndcg10"]
        print(
            f"patched {item['key']}: n={len(curve['ndcg10'])} "
            f"ndcg10=[{min(curve['ndcg10']):.3f}, {max(curve['ndcg10']):.3f}]",
            flush=True,
        )

    with open(data_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(data_path, flush=True)


if __name__ == "__main__":
    main()
