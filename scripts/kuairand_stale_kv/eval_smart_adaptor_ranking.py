#!/usr/bin/env python3
"""Catalog / sampled NDCG for trained SmartAdaptor checkpoints.

Replays the walk's sparse embedding log once, then scores every variant
(and RecencyDeltaAttentionV2) against the same live item table.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
EMB_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_embedding_only_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, PACKAGE_DIR, EMB_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from run_smart_adaptor_ablation import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_V2,
    _batch_from_cache,
    json_dump,
    load_walk_cache,
    maybe_load_v2,
)
from sidecar import apply_correction, normalize  # noqa: E402
from sidecar_v2 import model_forward_v2  # noqa: E402
from smart_adaptor import SmartAdaptor, model_forward_smart  # noqa: E402


VARIANT_ORDER = (
    "mean_none",
    "attn_none",
    "attn_pos_add",
    "attn_rec_add",
    "attn_both_add",
    "attn_pos_mul",
    "attn_both_mul",
    "mean_both_add",
    "attn_both_mul_global",
    "attention_v2",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--from-cache", default=DEFAULT_CACHE)
    result.add_argument(
        "--ckpt-dir",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/smart_adaptor_ablation",
        ),
    )
    result.add_argument("--v2-checkpoint", default=DEFAULT_V2)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--ndcg-k", type=int, default=50)
    return result


def load_smart_ckpt(path: str, device: torch.device) -> SmartAdaptor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    dim = int(cfg.pop("dim"))
    model = SmartAdaptor(dim, **cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def corrected_users(
    model: torch.nn.Module,
    data,
    device: torch.device,
    batch_size: int,
    kind: str,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for start in range(0, len(data), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(data)))
        user = data.u_stale[indices].to(device)
        if kind == "smart":
            residual = model_forward_smart(model, data, indices, device)
        else:
            residual = model_forward_v2(model, data, indices, device)
        chunks.append(apply_correction(user, residual).detach().cpu())
    return torch.cat(chunks, dim=0)


def _graded_ndcg(predicted: Sequence[int], ideal: Sequence[int], k: int) -> float:
    relevance = {int(item): float(k - rank) for rank, item in enumerate(ideal[:k])}
    dcg = sum(
        relevance.get(int(item), 0.0) / math.log2(rank + 2)
        for rank, item in enumerate(predicted[:k])
    )
    ideal_rel = sorted(relevance.values(), reverse=True)
    idcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(ideal_rel))
    return dcg / idcg if idcg else 1.0


@torch.no_grad()
def catalog_metrics_stack(
    users: torch.Tensor,
    oracle: torch.Tensor,
    target: int,
    table: torch.Tensor,
    k: int,
) -> List[Dict[str, float]]:
    catalog = F.normalize(table[1:], dim=-1)
    users_n = F.normalize(users.float(), dim=-1)
    oracle_n = F.normalize(oracle.float().view(1, -1), dim=-1)
    scores = users_n @ catalog.T
    oracle_scores = (oracle_n @ catalog.T).squeeze(0)
    top = (scores.topk(min(k, scores.shape[1]), dim=-1).indices + 1).cpu()
    oracle_top = (oracle_scores.topk(min(k, oracle_scores.shape[0])).indices + 1).cpu()
    oracle_list = [int(x) for x in oracle_top]
    rows: List[Dict[str, float]] = []
    target_index = int(target) - 1
    valid_target = 0 <= target_index < scores.shape[1]
    if valid_target:
        target_score = scores[:, target_index]
        ranks = (scores > target_score.unsqueeze(-1)).sum(dim=-1) + 1
    else:
        ranks = torch.full((users.shape[0],), float("nan"), device=scores.device)
    ranks_cpu = ranks.detach().cpu()
    for model_i in range(users.shape[0]):
        top_list = [int(x) for x in top[model_i]]
        rank = float(ranks_cpu[model_i])
        hit = float(rank <= k) if math.isfinite(rank) else float("nan")
        ndcg = (
            1.0 / math.log2(rank + 1)
            if math.isfinite(rank) and rank <= k
            else (0.0 if math.isfinite(rank) else float("nan"))
        )
        rows.append(
            {
                "sidecar_ndcg50": ndcg,
                "sidecar_hr50": hit,
                "sidecar_rank": rank,
                "sidecar_fidelity_ndcg50": _graded_ndcg(top_list, oracle_list, k),
            }
        )
    return rows


@torch.no_grad()
def sampled_ndcg_stack(
    users: torch.Tensor, sampled_emb: torch.Tensor, k: int
) -> List[float]:
    scores = F.normalize(users.float(), dim=-1) @ F.normalize(
        sampled_emb.float(), dim=-1
    ).T
    target = scores[:, :1]
    ranks = (scores[:, 1:] >= target).sum(dim=-1) + 1
    out: List[float] = []
    for rank in ranks.tolist():
        out.append(1.0 / math.log2(rank + 1) if rank <= k else 0.0)
    return out


@torch.no_grad()
def rank_all(
    corrected: Mapping[str, torch.Tensor],
    eval_data,
    eval_rank: Sequence[Mapping[str, Any]],
    sparse_log: Sequence[Tuple[int, torch.Tensor, torch.Tensor]],
    initial_table: torch.Tensor,
    device: torch.device,
    ndcg_k: int,
) -> Dict[str, List[Dict[str, Any]]]:
    names = list(corrected.keys())
    stacked = torch.stack([corrected[name] for name in names], dim=1)  # [N, M, D]
    table = initial_table.float().to(device)
    applied = 0
    per_model: Dict[str, List[Dict[str, Any]]] = {name: [] for name in names}
    n = len(eval_rank)
    t0 = time.time()
    for index, payload in enumerate(eval_rank):
        need = int(payload["n_sparse_updates"])
        while applied < need:
            _uid, ids, values = sparse_log[applied]
            table[ids.to(device=device, dtype=torch.long)] = values.float().to(device)
            applied += 1
        users = stacked[index].to(device)
        oracle = eval_data.u_oracle[index].to(device)
        catalog_rows = catalog_metrics_stack(
            users, oracle, int(payload["target"]), table, ndcg_k
        )
        sampled = sampled_ndcg_stack(
            users, payload["sampled_emb"].to(device), ndcg_k
        )
        visit = int(payload["visit"])
        user_id = int(payload["user_id"])
        for name, metrics, sampled_val in zip(names, catalog_rows, sampled):
            per_model[name].append(
                {
                    "user_id": user_id,
                    "visit": visit,
                    "stale_ndcg50": float(payload["stale_ndcg50"]),
                    "oracle_ndcg50": float(payload["oracle_ndcg50"]),
                    "stale_sampled_ndcg50": float(payload["stale_sampled_ndcg50"]),
                    "oracle_sampled_ndcg50": float(payload["oracle_sampled_ndcg50"]),
                    "stale_fidelity_ndcg50": float(payload["stale_fidelity_ndcg50"]),
                    "sidecar_sampled_ndcg50": float(sampled_val),
                    **metrics,
                }
            )
        if (index + 1) % 1000 == 0 or index + 1 == n:
            print(
                f"  ranking {index + 1}/{n} "
                f"elapsed={time.time() - t0:.1f}s "
                f"fid={per_model[names[0]][-1]['sidecar_fidelity_ndcg50']:.4f}",
                flush=True,
            )
    return per_model


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    keys = (
        "stale_ndcg50",
        "sidecar_ndcg50",
        "oracle_ndcg50",
        "stale_sampled_ndcg50",
        "sidecar_sampled_ndcg50",
        "oracle_sampled_ndcg50",
        "stale_fidelity_ndcg50",
        "sidecar_fidelity_ndcg50",
    )

    def means(selected: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {
            key: float(np.nanmean([float(row[key]) for row in selected]))
            for key in keys
        }

    last = [row for row in rows if int(row["visit"]) == 200]
    out = {"overall": means(rows)}
    if last:
        out["visit200"] = means(last)
    return out


def plot_ranking(
    per_model: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    stale_drawn = False
    for name, rows in per_model.items():
        by_visit: Dict[int, List[float]] = defaultdict(list)
        stale_by: Dict[int, List[float]] = defaultdict(list)
        for row in rows:
            by_visit[int(row["visit"])].append(float(row["sidecar_fidelity_ndcg50"]))
            stale_by[int(row["visit"])].append(float(row["stale_fidelity_ndcg50"]))
        xs = sorted(by_visit)
        if not stale_drawn:
            axes[0].plot(
                xs,
                [float(np.mean(stale_by[x])) for x in xs],
                color="#7f7f7f",
                linestyle="--",
                label="frozen KV",
            )
            stale_drawn = True
        axes[0].plot(xs, [float(np.mean(by_visit[x])) for x in xs], label=name, lw=1.5)
    axes[0].set_xlabel("visit")
    axes[0].set_ylabel("fidelity NDCG@50")
    axes[0].set_title("Oracle-list fidelity")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[0].grid(True, alpha=0.25)

    names = list(per_model)
    fid = [
        float(np.mean([row["sidecar_fidelity_ndcg50"] for row in per_model[n]]))
        for n in names
    ]
    ndcg = [
        float(np.nanmean([row["sidecar_ndcg50"] for row in per_model[n]]))
        for n in names
    ]
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, fid, width=0.36, label="fidelity@50")
    axes[1].bar(x + 0.18, ndcg, width=0.36, label="target NDCG@50")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    axes[1].set_title("overall ranking")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"wrote {output_path}", flush=True)


def main() -> None:
    args = parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    cache = load_walk_cache(args.from_cache)
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial_table = cache["initial_table"]
    dim = int(eval_data.u_stale.shape[-1])
    del cache

    corrected: Dict[str, torch.Tensor] = {}
    for name in VARIANT_ORDER:
        if name == "attention_v2":
            model = maybe_load_v2(args.v2_checkpoint, dim, device)
            if model is None:
                continue
            print(f"=== forward {name} ===", flush=True)
            corrected[name] = corrected_users(
                model, eval_data, device, args.batch_size, "v2"
            )
            del model
            continue
        path = os.path.join(args.ckpt_dir, f"{name}.pt")
        if not os.path.isfile(path):
            print(f"skip missing {path}", flush=True)
            continue
        print(f"=== forward {name} ===", flush=True)
        model = load_smart_ckpt(path, device)
        corrected[name] = corrected_users(
            model, eval_data, device, args.batch_size, "smart"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("=== catalog ranking (shared table replay) ===", flush=True)
    per_model = rank_all(
        corrected,
        eval_data,
        eval_rank,
        sparse_log,
        initial_table,
        device,
        args.ndcg_k,
    )
    angle_summary = json.load(open(os.path.join(args.ckpt_dir, "summary.json")))
    ranking_summary: Dict[str, Any] = {}
    print(
        f"{'variant':22s} {'angle':>7s} {'fid@50':>8s} {'Δfid':>8s} "
        f"{'ndcg@50':>8s} {'samp@50':>8s} {'v200fid':>8s}"
    )
    stale_fid = float(
        np.mean([row["stale_fidelity_ndcg50"] for row in next(iter(per_model.values()))])
    )
    stale_ndcg = float(
        np.nanmean([row["stale_ndcg50"] for row in next(iter(per_model.values()))])
    )
    oracle_ndcg = float(
        np.nanmean([row["oracle_ndcg50"] for row in next(iter(per_model.values()))])
    )
    print(
        f"{'frozen_kv':22s} {angle_summary['variants']['mean_none']['quality']['stale_angle_deg']:7.3f} "
        f"{stale_fid:8.4f} {0.0:8.4f} {stale_ndcg:8.4f} "
        f"{float(np.mean([r['stale_sampled_ndcg50'] for r in next(iter(per_model.values()))])):8.4f} "
        f"{float(np.mean([r['stale_fidelity_ndcg50'] for r in next(iter(per_model.values())) if int(r['visit'])==200])):8.4f}"
    )
    for name, rows in per_model.items():
        quality = summarize(rows)
        angle = angle_summary["variants"].get(name, {}).get("quality", {})
        if name == "attention_v2":
            angle = angle_summary["variants"].get("attention_v2_ref", {}).get(
                "quality", {}
            )
        ranking_summary[name] = {
            "angle_deg": angle.get("sidecar_angle_deg"),
            **quality,
        }
        ov = quality["overall"]
        v200 = quality.get("visit200", {})
        print(
            f"{name:22s} {float(angle.get('sidecar_angle_deg') or float('nan')):7.3f} "
            f"{ov['sidecar_fidelity_ndcg50']:8.4f} "
            f"{ov['sidecar_fidelity_ndcg50'] - ov['stale_fidelity_ndcg50']:8.4f} "
            f"{ov['sidecar_ndcg50']:8.4f} "
            f"{ov['sidecar_sampled_ndcg50']:8.4f} "
            f"{v200.get('sidecar_fidelity_ndcg50', float('nan')):8.4f}"
        )
    print(
        f"{'oracle':22s} {'0.000':>7s} {1.0:8.4f} {1.0 - stale_fid:8.4f} "
        f"{oracle_ndcg:8.4f}"
    )
    plot_ranking(per_model, os.path.join(args.ckpt_dir, "ranking.png"))
    angle_summary["ranking"] = ranking_summary
    json_dump(os.path.join(args.ckpt_dir, "summary.json"), angle_summary)
    json_dump(os.path.join(args.ckpt_dir, "ranking.json"), ranking_summary)
    print(f"wrote {os.path.join(args.ckpt_dir, 'ranking.json')}", flush=True)


if __name__ == "__main__":
    main()
