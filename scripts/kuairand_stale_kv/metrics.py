"""Ranking, fidelity, uncertainty, and trend metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


def angle_degrees(a: torch.Tensor, b: torch.Tensor) -> float:
    cosine = float((normalize(a) * normalize(b)).sum())
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))


def _graded_ndcg(
    predicted: Sequence[int], ideal: Sequence[int], k: int = 10
) -> float:
    relevance = {
        int(item): float(k - rank)
        for rank, item in enumerate(ideal[:k])
    }
    dcg = sum(
        relevance.get(int(item), 0.0) / math.log2(rank + 2)
        for rank, item in enumerate(predicted[:k])
    )
    ideal_relevance = sorted(relevance.values(), reverse=True)
    idcg = sum(
        value / math.log2(rank + 2)
        for rank, value in enumerate(ideal_relevance)
    )
    return dcg / idcg if idcg else 1.0


@torch.no_grad()
def evaluate_embedding(
    user: torch.Tensor,
    oracle: torch.Tensor,
    target_item: int | None,
    embedding_table: torch.Tensor,
    *,
    k: int = 10,
) -> Dict[str, float]:
    device = embedding_table.device
    user = normalize(user.to(device)).view(1, -1)
    oracle = normalize(oracle.to(device)).view(1, -1)
    catalog = normalize(embedding_table[1:])
    scores = user @ catalog.T
    oracle_scores = oracle @ catalog.T
    top = scores.topk(min(k, scores.shape[1]), dim=-1).indices[0] + 1
    oracle_top = (
        oracle_scores.topk(min(k, oracle_scores.shape[1]), dim=-1).indices[0]
        + 1
    )
    top_list = [int(x) for x in top.cpu()]
    oracle_list = [int(x) for x in oracle_top.cpu()]
    overlap = len(set(top_list) & set(oracle_list)) / float(max(len(top_list), 1))
    cosine = float((user * oracle).sum())
    metrics: Dict[str, float] = {
        "cosine_vs_oracle": cosine,
        "angle_deg_vs_oracle": math.degrees(
            math.acos(min(max(cosine, -1.0), 1.0))
        ),
        "l2_vs_oracle": float((user - oracle).norm()),
        "top10_overlap_vs_oracle": overlap,
        "fidelity_ndcg10_vs_oracle": _graded_ndcg(
            top_list, oracle_list, k=k
        ),
        "target_rank": float("nan"),
        "hr10": float("nan"),
        "ndcg10": float("nan"),
        "mrr": float("nan"),
    }
    if target_item is None:
        return metrics
    target_index = int(target_item) - 1
    target_score = scores[0, target_index]
    rank = int((scores[0] > target_score).sum()) + 1
    metrics.update(
        {
            "target_rank": float(rank),
            "hr10": float(rank <= k),
            "ndcg10": 1.0 / math.log2(rank + 1) if rank <= k else 0.0,
            "mrr": 1.0 / rank,
        }
    )
    return metrics


@torch.no_grad()
def sampled_target_metrics(
    user: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    *,
    k: int = 10,
) -> Dict[str, float]:
    scores = normalize(user).view(1, -1) @ normalize(candidate_embeddings).T
    rank = int((scores[0, 1:] >= scores[0, 0]).sum()) + 1
    hit = float(rank <= k)
    ndcg = 1.0 / math.log2(rank + 1) if rank <= k else 0.0
    return {
        "sampled_target_rank": float(rank),
        "sampled_hr10": float(rank <= 10),
        "sampled_ndcg10": 1.0 / math.log2(rank + 1) if rank <= 10 else 0.0,
        f"sampled_hr{k}": hit,
        f"sampled_ndcg{k}": ndcg,
        "sampled_mrr": 1.0 / rank,
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    rng: np.random.Generator,
    n_bootstrap: int = 1000,
) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size <= 1:
        value = float(array[0]) if array.size else float("nan")
        return value, value
    choices = rng.integers(
        0, array.size, size=(n_bootstrap, array.size)
    )
    means = array[choices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(
        np.quantile(means, 0.975)
    )


def aggregate_method_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    seed: int,
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[int, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["interaction_index"]), str(row["method"]))].append(row)
    rng = np.random.default_rng(seed)
    output: List[Dict[str, Any]] = []
    metric_names = [
        "angle_deg_vs_oracle",
        "top10_overlap_vs_oracle",
        "fidelity_ndcg10_vs_oracle",
        "hr10",
        "ndcg10",
        "mrr",
        "sampled_hr10",
        "sampled_ndcg10",
        "sampled_mrr",
        "staleness_score",
    ]
    for (interaction_index, method), group in sorted(grouped.items()):
        record: Dict[str, Any] = {
            "interaction_index": interaction_index,
            "method": method,
            "n_users": len(group),
            "n_evaluable_next": sum(
                1 for row in group if bool(row.get("evaluable_next", True))
            ),
        }
        for metric in metric_names:
            values = [
                float(row[metric])
                for row in group
                if metric in row and np.isfinite(float(row[metric]))
            ]
            if not values:
                continue
            record[metric] = float(np.mean(values))
            record[f"{metric}_ci95"] = list(bootstrap_mean_ci(values, rng))
        output.append(record)
    return output


def trend_diagnostics(
    aggregate: Sequence[Mapping[str, Any]],
    method: str = "stale",
) -> Dict[str, float | bool]:
    rows = sorted(
        [row for row in aggregate if row["method"] == method],
        key=lambda row: int(row["interaction_index"]),
    )
    if len(rows) < 3:
        return {
            "enough_points": False,
            "angle_slope": float("nan"),
            "angle_spearman": float("nan"),
            "ndcg_gap_slope": float("nan"),
            "sampled_ndcg_gap_slope": float("nan"),
        }
    x = np.asarray(
        [row["interaction_index"] for row in rows], dtype=np.float64
    )
    angle = np.asarray(
        [row.get("angle_deg_vs_oracle", np.nan) for row in rows],
        dtype=np.float64,
    )
    ndcg = np.asarray(
        [row.get("ndcg10", np.nan) for row in rows], dtype=np.float64
    )
    oracle_rows = {
        int(row["interaction_index"]): float(row.get("ndcg10", np.nan))
        for row in aggregate
        if row["method"] == "oracle"
    }
    oracle = np.asarray(
        [oracle_rows.get(int(index), np.nan) for index in x],
        dtype=np.float64,
    )
    gaps = oracle - ndcg
    sampled_ndcg = np.asarray(
        [row.get("sampled_ndcg10", np.nan) for row in rows],
        dtype=np.float64,
    )
    oracle_sampled_rows = {
        int(row["interaction_index"]): float(
            row.get("sampled_ndcg10", np.nan)
        )
        for row in aggregate
        if row["method"] == "oracle"
    }
    oracle_sampled = np.asarray(
        [oracle_sampled_rows.get(int(index), np.nan) for index in x],
        dtype=np.float64,
    )
    sampled_gaps = oracle_sampled - sampled_ndcg
    valid_gap = np.isfinite(gaps)
    valid_sampled_gap = np.isfinite(sampled_gaps)
    valid_angle = np.isfinite(angle)
    if valid_angle.sum() >= 2:
        angle_slope = float(np.polyfit(x[valid_angle], angle[valid_angle], 1)[0])
        angle_spearman = float(
            pd.Series(x[valid_angle]).corr(
                pd.Series(angle[valid_angle]), method="spearman"
            )
        )
    else:
        angle_slope = float("nan")
        angle_spearman = float("nan")
    gap_slope = (
        float(np.polyfit(x[valid_gap], gaps[valid_gap], 1)[0])
        if valid_gap.sum() >= 2
        else float("nan")
    )
    sampled_gap_slope = (
        float(
            np.polyfit(
                x[valid_sampled_gap], sampled_gaps[valid_sampled_gap], 1
            )[0]
        )
        if valid_sampled_gap.sum() >= 2
        else float("nan")
    )
    return {
        "enough_points": True,
        "angle_slope": angle_slope,
        "angle_spearman": angle_spearman,
        "ndcg_gap_slope": gap_slope,
        "sampled_ndcg_gap_slope": sampled_gap_slope,
        "supports_progressive_angle_drift": bool(
            np.isfinite(angle_slope)
            and np.isfinite(angle_spearman)
            and angle_slope > 0
            and angle_spearman > 0
        ),
        "supports_progressive_accuracy_gap": bool(
            (np.isfinite(gap_slope) and gap_slope > 0)
            or (np.isfinite(sampled_gap_slope) and sampled_gap_slope > 0)
        ),
    }

