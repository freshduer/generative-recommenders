#!/usr/bin/env python3
"""Figure 14: core-component ablations for AngularAdapter and CPU rebuild.

(a) AngularAdapter algorithm ablation on KuaiRand-27K / KuaiRec / RecFlow.
    Four serving variants are scored as catalog fidelity NDCG@10 versus a
    full-recompute Oracle, using the frozen-KV walk caches and SmartAdaptor
    (position/recency gates, Top-K, spherical tangent update).

(b) Async CPU KV rebuild system ablation on KuaiRand-27K in the first
    10 minutes of a dense-publish window. The plotted operating point is
    the largest QPS whose P99 stays inside the 30 ms SLO, plus the 10-min
    Fresh-KV hit rate at that point. Mechanisms: naive shared LLC + FIFO,
    static CAT/MBA, Algorithm 1 P99-aware CAT/MBA, then s_u = p_hit(Δt)/C(L).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
STALE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, "kuairand_stale_kv"))
CPU_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, "cpu_dense_update"))
MIG_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, "dense_migration"))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
FIG14_DIR = os.path.join(
    REPO_ROOT, "results", "paper_figures", "eval", "fig14_ablation"
)
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, CPU_DIR, MIG_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.nn.functional as F

from metrics import _graded_ndcg  # noqa: E402
from run_smart_adaptor_ablation import (  # noqa: E402
    _batch_from_cache,
    load_walk_cache,
    train_one,
)
from sidecar import apply_correction, normalize  # noqa: E402
from smart_adaptor import SmartAdaptor, build_smart_adaptor, model_forward_smart  # noqa: E402

from config import ModelConfig, PriorityConfig  # noqa: E402
from controller import L3CatConfig, L3CatController, L3CatState  # noqa: E402
from priority import (  # noqa: E402
    HighValueQueue,
    cpu_prefill_cost,
    ewma_rate,
    load_measured_cost,
    p_hit,
)
from topology import apply_l3_split  # noqa: E402
from trace import load_day, scale_qps, window as trace_window  # noqa: E402


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "kuairand": {
        "csv_name": "kuairand",
        "label": "KuaiRand-27K",
        "cache": os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        ),
        "ckpt_dir": os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/smart_adaptor_ablation",
        ),
        "train_visit_end": 160,
    },
    "kuairec": {
        "csv_name": "kuairec",
        "label": "KuaiRec",
        "cache": os.path.join(
            REPO_ROOT,
            "results/kuairec_embedding_only_kv/"
            "impact_ablation_u40_e12_v48/impact/walk_cache.pt",
        ),
        "ckpt_dir": os.path.join(FIG14_DIR, "ckpts", "kuairec"),
        "train_visit_end": 36,
    },
    "recflow": {
        "csv_name": "recflow",
        "label": "RecFlow",
        "cache": os.path.join(
            REPO_ROOT,
            "results/recflow_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        ),
        "ckpt_dir": os.path.join(FIG14_DIR, "ckpts", "recflow"),
        "train_visit_end": 160,
    },
}
ADAPTER_VARIANTS = {
    "topk_nopos": "attn_none",
    "full": "attn_both_mul",
}
METHOD_ORDER = ("stale", "ang_mean", "topk_nopos", "full")
METHOD_LABELS = {
    "stale": "DLRM-emb-opt",
    "ang_mean": "Ang-Mean",
    "topk_nopos": "Top-K (w/o Pos/Rec)",
    "full": "Full AngularAdapter (Ours)",
}
REBUILD_ORDER = ("naive", "static_llc", "adaptive_llc", "priority")
REBUILD_LABELS = {
    "naive": "Naive CPU",
    "static_llc": "+Static LLC",
    "adaptive_llc": "+Adaptive LLC",
    "priority": "+User Priority (Full)",
}
L3_TRACE = os.path.join(CPU_DIR, "data", "l3_trace.npz")
MEASURED_COST = os.path.join(CPU_DIR, "data", "gpu25_epyc7513", "measured_cost.json")
TARGET_QPS = 795.73  # KuaiRand-27K 30 ms P99 knee from data_16k.json
STATIC_WAYS = 4
STATIC_MBA = 60
TOTAL_WAYS = 15
SLO_MS = 30.0
WINDOW_S = 600.0


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: str, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def load_smart_ckpt(path: str, device: torch.device) -> SmartAdaptor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    dim = int(cfg.pop("dim"))
    model = SmartAdaptor(dim, **cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


def save_smart_ckpt(
    path: str,
    model: SmartAdaptor,
    name: str,
    dim: int,
    extra: Mapping[str, Any],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cfg = {
        "dim": dim,
        "top_k": model.top_k,
        "token_dim": model.token_dim,
        "attn_dim": model.attn_dim,
        "mlp_hidden": model.mlp_hidden,
        "context_mode": model.context_mode,
        "encoding_mode": model.encoding_mode,
        "pooling": model.pooling,
        "head_mode": model.head_mode,
        "use_global_token": model.use_global_token,
    }
    torch.save(
        {"name": name, "state_dict": model.state_dict(), "config": cfg, **dict(extra)},
        path,
    )


@torch.no_grad()
def corrected_users(
    model: SmartAdaptor,
    data,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for start in range(0, len(data), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(data)))
        user = data.u_stale[indices].to(device)
        residual = model_forward_smart(model, data, indices, device)
        chunks.append(apply_correction(user, residual).detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def ang_mean_users(data, device: torch.device, batch_size: int) -> torch.Tensor:
    """Mean of changed-item Δe, then the same spherical tangent update."""
    chunks: List[torch.Tensor] = []
    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        user = data.u_stale[start:stop].to(device)
        delta = data.delta[start:stop].float().to(device)
        lengths = data.lengths[start:stop].to(device)
        width = delta.shape[1]
        seq = torch.arange(width, device=device).view(1, -1)
        valid = seq < lengths.view(-1, 1)
        changed = valid & (delta.norm(dim=-1) > 1e-6)
        weights = changed.float()
        residual = (weights.unsqueeze(-1) * delta).sum(dim=1) / weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        chunks.append(apply_correction(user, residual).detach().cpu())
    return torch.cat(chunks, dim=0)


def live_table(payload: Mapping[str, Any]) -> Optional[torch.Tensor]:
    table = payload.get("initial_table")
    if table is None:
        return None
    table = table.float().clone()
    sparse = payload.get("sparse_log") or []
    for entry in sparse:
        if not isinstance(entry, (tuple, list)) or len(entry) < 3:
            continue
        _uid, ids, values = entry[0], entry[1], entry[2]
        table[ids.long()] = values.float()
    return table


@torch.no_grad()
def fidelity_ndcg10_catalog(
    users: torch.Tensor,
    oracle: torch.Tensor,
    table: torch.Tensor,
    *,
    k: int,
    chunk: int,
    device: torch.device,
) -> float:
    catalog = F.normalize(table[1:].float().to(device), dim=-1)
    scores_acc: List[float] = []
    n = int(users.shape[0])
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        u = F.normalize(users[start:stop].float().to(device), dim=-1)
        o = F.normalize(oracle[start:stop].float().to(device), dim=-1)
        pred = (u @ catalog.T).topk(min(k, catalog.shape[0]), dim=-1).indices
        ideal = (o @ catalog.T).topk(min(k, catalog.shape[0]), dim=-1).indices
        for pred_row, ideal_row in zip(pred.tolist(), ideal.tolist()):
            scores_acc.append(_graded_ndcg(pred_row, ideal_row, k=k))
    return float(np.mean(scores_acc) * 100.0) if scores_acc else float("nan")


@torch.no_grad()
def fidelity_ndcg10_candidates(
    users: torch.Tensor,
    oracle: torch.Tensor,
    candidates: torch.Tensor,
    *,
    k: int,
    chunk: int,
    device: torch.device,
) -> float:
    scores_acc: List[float] = []
    n = int(users.shape[0])
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        u = F.normalize(users[start:stop].float().to(device), dim=-1)
        o = F.normalize(oracle[start:stop].float().to(device), dim=-1)
        cand = F.normalize(candidates[start:stop].float().to(device), dim=-1)
        pred = torch.einsum("bd,bcd->bc", u, cand).topk(min(k, cand.shape[1]), dim=-1).indices
        ideal = torch.einsum("bd,bcd->bc", o, cand).topk(min(k, cand.shape[1]), dim=-1).indices
        for pred_row, ideal_row in zip(pred.tolist(), ideal.tolist()):
            scores_acc.append(_graded_ndcg(pred_row, ideal_row, k=k))
    return float(np.mean(scores_acc) * 100.0) if scores_acc else float("nan")


def ensure_adapter(
    *,
    name: str,
    ckpt_dir: str,
    dim: int,
    train_data,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> SmartAdaptor:
    path = os.path.join(ckpt_dir, f"{name}.pt")
    if os.path.isfile(path) and not args.retrain:
        print(f"  load {path}", flush=True)
        return load_smart_ckpt(path, device)
    print(f"  train {name} n_train={int(train_idx.numel())} epochs={args.epochs}", flush=True)
    model = build_smart_adaptor(
        dim,
        name,
        top_k=int(args.top_k),
        token_dim=32,
        attn_dim=32,
        mlp_hidden=64,
    )
    if int(train_idx.numel()) < 8 or int(val_idx.numel()) < 4:
        raise RuntimeError(f"{name}: not enough train/val rows")
    model, report = train_one(
        model,
        train_data,
        train_idx,
        val_idx,
        device,
        epochs=int(args.epochs),
        batch_size=min(int(args.batch_size), int(train_idx.numel())),
        lr=1e-3,
        patience=int(args.patience),
        angle_aux_weight=0.25,
    )
    save_smart_ckpt(path, model, name, dim, {"report": report})
    print(f"  saved {path} val_cos={report['best_val_cosine']:.4f}", flush=True)
    return model.to(device).eval()


def run_adapter_dataset(
    key: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    spec = DATASET_SPECS[key]
    print(f"\n=== adapter ablation {key} ===", flush=True)
    t0 = time.time()
    cache = load_walk_cache(spec["cache"])
    eval_data = _batch_from_cache(cache["eval_data"])
    train_data = _batch_from_cache(cache["train_data"])
    table = live_table(cache)
    dim = int(eval_data.u_stale.shape[-1])
    n_eval = len(eval_data)
    if args.max_eval and n_eval > int(args.max_eval):
        eval_data = eval_data.index(torch.arange(int(args.max_eval)))
        n_eval = len(eval_data)
    eval_data.tokens = None
    train_data.tokens = None
    del cache

    visits = eval_data.interaction_indices
    train_idx = torch.where(train_data.interaction_indices <= int(spec["train_visit_end"]))[0]
    val_idx = torch.where(train_data.interaction_indices > int(spec["train_visit_end"]))[0]
    if int(val_idx.numel()) < 4:
        perm = torch.randperm(len(train_data))
        n_val = max(4, len(train_data) // 5)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    if args.max_train and int(train_idx.numel()) > int(args.max_train):
        train_idx = train_idx[torch.randperm(int(train_idx.numel()))[: int(args.max_train)]]
    os.makedirs(spec["ckpt_dir"], exist_ok=True)

    vectors: Dict[str, torch.Tensor] = {
        "stale": normalize(eval_data.u_stale.float()),
        "ang_mean": ang_mean_users(eval_data, device, int(args.batch_size)),
    }
    for method_id, ablation_name in ADAPTER_VARIANTS.items():
        model = ensure_adapter(
            name=ablation_name,
            ckpt_dir=spec["ckpt_dir"],
            dim=dim,
            train_data=train_data,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            args=args,
        )
        vectors[method_id] = corrected_users(model, eval_data, device, int(args.batch_size))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del train_data

    oracle = normalize(eval_data.u_oracle.float())
    source = "catalog" if table is not None else "candidates"
    rows: List[Dict[str, Any]] = []
    meta_quality: Dict[str, float] = {}
    for method_id in METHOD_ORDER:
        if table is not None:
            value = fidelity_ndcg10_catalog(
                vectors[method_id],
                oracle,
                table,
                k=int(args.ndcg_k),
                chunk=int(args.rank_chunk),
                device=device,
            )
        else:
            value = fidelity_ndcg10_candidates(
                vectors[method_id],
                oracle,
                eval_data.candidates,
                k=int(args.ndcg_k),
                chunk=int(args.rank_chunk),
                device=device,
            )
        meta_quality[method_id] = value
        rows.append(
            {
                "dataset": spec["csv_name"],
                "dataset_label": spec["label"],
                "method_id": method_id,
                "method": METHOD_LABELS[method_id],
                "rndcg10_pct": round(value, 4),
                "n_eval": int(n_eval),
                "source": source,
                "mean_visit": float(visits.float().mean()),
            }
        )
        print(
            f"  {METHOD_LABELS[method_id]:28s} rNDCG@10={value:.2f}%  n={n_eval}  {source}",
            flush=True,
        )
    meta = {
        "dataset": key,
        "cache": spec["cache"],
        "ckpt_dir": spec["ckpt_dir"],
        "dim": dim,
        "n_eval": n_eval,
        "source": source,
        "quality": meta_quality,
        "wall_s": time.time() - t0,
        "catalog_items": None if table is None else int(table.shape[0] - 1),
    }
    print(f"  done {key} wall={meta['wall_s']:.0f}s", flush=True)
    return rows, meta


def mix_l3_latency(none: np.ndarray, same: np.ndarray, rebuild_ways: int) -> np.ndarray:
    span = max(TOTAL_WAYS - 3, 1)
    mix = float(np.clip((int(rebuild_ways) - 1) / span, 0.0, 1.0))
    return (1.0 - mix) * none + mix * same


def rebuild_speed_factor(rebuild_ways: int, mba_pct: int) -> float:
    way = 0.50 + 0.50 * (float(rebuild_ways) / float(max(TOTAL_WAYS - 2, 1)))
    mba = 0.70 + 0.30 * (float(mba_pct) / 100.0)
    return max(0.25, way * mba)


def paper_score(rate: float, last_seen: float, now: float, length: int, model: ModelConfig, tau_s: float) -> float:
    """s_u = p̂_hit(Δt_u) / C(L_u) as written in the paper."""
    hit = p_hit(rate, last_seen, now, tau_s)
    if hit <= 1e-12:
        return 0.0
    return hit / max(cpu_prefill_cost(int(length), model, "measured"), 1e-12)


def simulate_rebuild(
    *,
    name: str,
    t: np.ndarray,
    users: np.ndarray,
    lengths: np.ndarray,
    publish_at: float,
    horizon_s: float,
    none: np.ndarray,
    same: np.ndarray,
    isolate: bool,
    adaptive: bool,
    use_priority: bool,
    n_workers: int,
    slo_ms: float,
    seed: int,
    model: ModelConfig,
    prio: PriorityConfig,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    users = np.unique(users, return_inverse=True)[1].astype(np.int64)
    n_users = int(users.max()) + 1 if users.size else 1
    last_seen = np.full(n_users, -1.0, dtype=np.float64)
    rate = np.zeros(n_users, dtype=np.float64)
    user_len = np.zeros(n_users, dtype=np.int64)
    pre = t < float(publish_at)
    post = (t >= float(publish_at)) & (t < float(publish_at) + float(horizon_s))
    # Warmup: EWMA rates and KV membership. Dense publish then invalidates all
    # of these users, so FIFO has a long catalog and priority can prefer hits.
    for arrive, uid, length in zip(t[pre], users[pre], lengths[pre]):
        uid_i = int(uid)
        rate[uid_i] = ewma_rate(
            float(rate[uid_i]), float(last_seen[uid_i]), float(arrive), prio.tau_s
        )
        last_seen[uid_i] = float(arrive)
        user_len[uid_i] = max(user_len[uid_i], int(length))

    start_ways = STATIC_WAYS if isolate else (TOTAL_WAYS - 1)
    start_mba = STATIC_MBA if isolate else 100
    ctrl = L3CatController(
        L3CatConfig(
            total_ways=TOTAL_WAYS,
            slo_ms=float(slo_ms),
            window_s=1.0,
            high=0.8,
            low=0.5,
            serve_min=2,
            rebuild_min=1,
            mba_min=20,
            mba_max=100,
            mba_step=20,
        )
    )
    ctrl.rebuild_ways = int(start_ways)
    ctrl.mba_pct = int(start_mba)
    ctrl._window_end = float(publish_at) + ctrl.cfg.window_s
    ctrl.last = L3CatState(ctrl.rebuild_ways, ctrl.serve_ways, ctrl.mba_pct, 0.0, 0)

    kv_epoch = np.zeros(n_users, dtype=np.int32)
    have_kv = user_len > 0
    published = False
    epoch = 0
    fifo: deque = deque()
    heap = HighValueQueue(model, prio)
    cpu_free = np.zeros(max(int(n_workers), 1), dtype=np.float64)
    pending: List[Tuple[float, int]] = []
    latencies: List[float] = []
    green = 0
    n_after = 0
    rebuilt = 0
    ways_hist: List[int] = []

    def current_ms(length: int) -> float:
        factor = rebuild_speed_factor(ctrl.rebuild_ways, ctrl.mba_pct)
        return float(cpu_prefill_cost(int(length) or 128, model, "measured")) / factor

    def enqueue(at: float) -> None:
        fifo.clear()
        heap._heap.clear()
        heap._live.clear()
        heap._seq = 0
        queued = np.flatnonzero(have_kv)
        if not use_priority:
            queued = rng.permutation(queued)
        for uid in queued:
            uid_i = int(uid)
            if kv_epoch[uid_i] >= epoch:
                continue
            length = int(user_len[uid_i]) or 128
            if use_priority:
                r = float(rate[uid_i]) if rate[uid_i] > 0 else 1e-4
                seen = float(last_seen[uid_i]) if last_seen[uid_i] >= 0 else at
                value = paper_score(r, seen, at, length, model, prio.tau_s)
                heap.push_score(uid_i, length, max(value, 1e-12 / max(length, 1)))
            else:
                fifo.append((uid_i, length))

    def pop_job() -> Optional[Tuple[int, int]]:
        if use_priority:
            item = heap.pop()
            if item is None:
                return None
            return item[0], item[1]
        if not fifo:
            return None
        return fifo.popleft()

    def schedule(at: float) -> None:
        nonlocal rebuilt
        for w in range(cpu_free.size):
            if cpu_free[w] > at + 1e-9:
                continue
            job = pop_job()
            if job is None:
                return
            uid, length = job
            finish = at + current_ms(length) / 1000.0
            cpu_free[w] = finish
            pending.append((finish, uid))
            rebuilt += 1

    def complete(at: float) -> None:
        keep: List[Tuple[float, int]] = []
        for finish, uid in pending:
            if finish <= at + 1e-12:
                kv_epoch[uid] = epoch
            else:
                keep.append((finish, uid))
        pending[:] = keep

    after_end = float(publish_at) + float(horizon_s)
    epoch = 1
    published = True
    kv_epoch[:] = 0
    enqueue(publish_at)
    cpu_free[:] = publish_at
    n_l3 = int(none.size)
    span = max(TOTAL_WAYS - 3, 1)
    post_idx = np.flatnonzero(post)
    for i in post_idx:
        arrive = float(t[i])
        uid = int(users[i])
        length = int(lengths[i])
        complete(arrive)
        if adaptive:
            ctrl.step(arrive)
        schedule(min(arrive, after_end))
        ways_hist.append(int(ctrl.rebuild_ways))

        rate[uid] = ewma_rate(float(rate[uid]), float(last_seen[uid]), arrive, prio.tau_s)
        last_seen[uid] = arrive
        user_len[uid] = max(user_len[uid], length)
        if (not have_kv[uid]) and kv_epoch[uid] < epoch:
            job_len = int(user_len[uid]) or int(length) or 128
            if use_priority:
                value = paper_score(
                    float(rate[uid]) if rate[uid] > 0 else 1e-4,
                    arrive,
                    arrive,
                    job_len,
                    model,
                    prio.tau_s,
                )
                heap.push_score(uid, job_len, max(value, 1e-12 / max(job_len, 1)))
            else:
                fifo.append((uid, job_len))
        have_kv[uid] = True

        mix_t = float(np.clip((int(ctrl.rebuild_ways) - 1) / span, 0.0, 1.0))
        li = int(rng.integers(0, n_l3))
        sample = (1.0 - mix_t) * float(none[li]) + mix_t * float(same[li])
        latencies.append(sample)
        n_after += 1
        if kv_epoch[uid] >= epoch:
            green += 1
        if adaptive:
            ctrl.observe(sample)

    complete(after_end)
    arr = np.asarray(latencies, dtype=np.float64)
    p99 = float(np.percentile(arr, 99)) if arr.size else float("nan")
    cover = 100.0 * float(green) / float(max(n_after, 1))
    applied = apply_l3_split(
        rebuild_ways=int(ctrl.rebuild_ways),
        mba_pct=int(ctrl.mba_pct),
        total_ways=TOTAL_WAYS,
    )
    return {
        "variant_id": name,
        "variant": REBUILD_LABELS[name],
        "p99_ms": p99,
        "traffic_coverage_pct": cover,
        "slo_ms": float(slo_ms),
        "n_req": int(n_after),
        "n_green": int(green),
        "rebuilt": int(rebuilt),
        "mean_rebuild_ways": float(np.mean(ways_hist)) if ways_hist else float(start_ways),
        "final_rebuild_ways": int(ctrl.rebuild_ways),
        "final_mba_pct": int(ctrl.mba_pct),
        "isolate": int(bool(isolate)),
        "adaptive": int(bool(adaptive)),
        "priority": int(bool(use_priority)),
        "n_workers": int(cpu_free.size),
        "resctrl_applied": int(bool(applied)),
        "p50_ms": float(np.percentile(arr, 50)) if arr.size else float("nan"),
    }


def run_rebuild(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== async CPU rebuild ablation (KuaiRand-27K) ===", flush=True)
    t0 = time.time()
    load_measured_cost(MEASURED_COST)
    blob = np.load(L3_TRACE, allow_pickle=True)
    none = np.asarray(blob["none"], dtype=np.float64)
    same = np.asarray(blob["same_llc"], dtype=np.float64)
    print(
        f"  L3 traces none_p99={np.percentile(none, 99):.2f}ms  "
        f"same_llc_p99={np.percentile(same, 99):.2f}ms",
        flush=True,
    )

    trace = load_day("kuairand", warmup_hours=2.0)
    publish_at = float(trace.day_start_s)
    horizon = float(args.horizon_s)
    warmup = trace_window(trace, 0.0, publish_at)
    post = trace_window(trace, publish_at, publish_at + horizon)
    natural = float(post.n) / max(horizon, 1.0)
    scale = float(args.target_qps) / max(natural, 1e-3)
    if scale > 1.01:
        print(
            f"  natural_qps={natural:.1f}  scale_qps x{scale:.2f} -> {args.target_qps:.1f}",
            flush=True,
        )
        post = scale_qps(post, scale, seed=int(args.seed))
    t = np.concatenate([warmup.t, post.t]).astype(np.float64)
    users = np.concatenate([warmup.user, post.user]).astype(np.int64)
    lengths = np.clip(
        np.concatenate([warmup.length, post.length]).astype(np.int64), 32, 8192
    )
    print(
        f"  warmup_users={int(np.unique(warmup.user).size)}  "
        f"window requests={int(post.n)} users={int(np.unique(post.user).size)} "
        f"mean_L={float(post.length.mean()):.0f}",
        flush=True,
    )

    model = ModelConfig()
    prio = PriorityConfig()
    configs = (
        ("naive", False, False, False),
        ("static_llc", True, False, False),
        ("adaptive_llc", True, True, False),
        ("priority", True, True, True),
    )
    rows: List[Dict[str, Any]] = []
    for name, isolate, adaptive, use_priority in configs:
        row = simulate_rebuild(
            name=name,
            t=t,
            users=users,
            lengths=lengths,
            publish_at=publish_at,
            horizon_s=horizon,
            none=none,
            same=same,
            isolate=isolate,
            adaptive=adaptive,
            use_priority=use_priority,
            n_workers=int(args.workers),
            slo_ms=float(args.slo_ms),
            seed=int(args.seed),
            model=model,
            prio=prio,
        )
        rows.append(row)
        print(
            f"  {row['variant']:24s} P99={row['p99_ms']:.2f}ms  "
            f"cover={row['traffic_coverage_pct']:.1f}%  rebuilt={row['rebuilt']}  "
            f"ways={row['mean_rebuild_ways']:.1f}",
            flush=True,
        )
    meta = {
        "dataset": "kuairand",
        "publish_at_s": publish_at,
        "horizon_s": horizon,
        "natural_qps": natural,
        "target_qps": float(args.target_qps),
        "slo_ms": float(args.slo_ms),
        "measured_cost": MEASURED_COST,
        "l3_trace": L3_TRACE,
        "algorithm": "L3CatController (scripts/cpu_dense_update/controller.py)",
        "score": "s_u = p_hit(delta_t_u) / C(L_u)",
        "wall_s": time.time() - t0,
    }
    return rows, meta


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Collect Figure 14 ablation CSVs.")
    result.add_argument("--part", default="all", choices=("all", "a", "b"))
    result.add_argument(
        "--datasets",
        default="kuairand,kuairec,recflow",
        help="Comma-separated keys for part (a)",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20261203)
    result.add_argument("--epochs", type=int, default=8)
    result.add_argument("--patience", type=int, default=3)
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--top-k", type=int, default=64)
    result.add_argument("--ndcg-k", type=int, default=10)
    result.add_argument("--rank-chunk", type=int, default=256)
    result.add_argument("--max-train", type=int, default=0)
    result.add_argument("--max-eval", type=int, default=0)
    result.add_argument("--retrain", action="store_true")
    result.add_argument("--horizon-s", type=float, default=WINDOW_S)
    result.add_argument("--target-qps", type=float, default=TARGET_QPS)
    result.add_argument("--slo-ms", type=float, default=SLO_MS)
    result.add_argument("--workers", type=int, default=2)
    result.add_argument(
        "--csv-a",
        default=os.path.join(FIG14_DIR, "fig14a_adapter_ablation.csv"),
    )
    result.add_argument(
        "--csv-b",
        default=os.path.join(FIG14_DIR, "fig14b_rebuild_ablation.csv"),
    )
    result.add_argument(
        "--meta-out",
        default=os.path.join(FIG14_DIR, "fig14_ablation_meta.json"),
    )
    result.add_argument("--quick", action="store_true")
    return result


def apply_quick(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.epochs = min(int(args.epochs), 4)
    args.max_train = args.max_train or 4000
    args.max_eval = args.max_eval or 800
    args.patience = min(int(args.patience), 2)
    args.horizon_s = min(float(args.horizon_s), 120.0)
    print("  quick mode enabled", flush=True)


def main() -> None:
    args = parser().parse_args()
    apply_quick(args)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    meta: Dict[str, Any] = {"args": vars(args), "part_a": {}, "part_b": {}}
    if os.path.isfile(args.meta_out):
        try:
            existing = json.load(open(args.meta_out))
            if isinstance(existing, dict):
                meta["part_a"] = dict(existing.get("part_a") or {})
                meta["part_b"] = dict(existing.get("part_b") or {})
        except (OSError, ValueError):
            pass

    if args.part in ("all", "a"):
        keys = [part.strip() for part in str(args.datasets).split(",") if part.strip()]
        unknown = [key for key in keys if key not in DATASET_SPECS]
        if unknown:
            raise SystemExit(f"unknown datasets {unknown}; choose from {sorted(DATASET_SPECS)}")
        rows_a: List[Dict[str, Any]] = []
        for key in keys:
            rows, info = run_adapter_dataset(key, args, device)
            rows_a.extend(rows)
            meta["part_a"][key] = info
            write_csv(
                args.csv_a,
                rows_a,
                (
                    "dataset",
                    "dataset_label",
                    "method_id",
                    "method",
                    "rndcg10_pct",
                    "n_eval",
                    "source",
                    "mean_visit",
                ),
            )
            json_dump(args.meta_out, meta)

    if args.part in ("all", "b"):
        rows_b, info_b = run_rebuild(args)
        meta["part_b"] = info_b
        write_csv(
            args.csv_b,
            rows_b,
            (
                "variant_id",
                "variant",
                "p99_ms",
                "traffic_coverage_pct",
                "slo_ms",
                "n_req",
                "n_green",
                "rebuilt",
                "mean_rebuild_ways",
                "final_rebuild_ways",
                "final_mba_pct",
                "isolate",
                "adaptive",
                "priority",
                "n_workers",
                "resctrl_applied",
                "p50_ms",
            ),
        )
        json_dump(args.meta_out, meta)
    print("finished Figure 14 data collection", flush=True)


if __name__ == "__main__":
    main()
