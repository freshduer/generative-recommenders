#!/usr/bin/env python3
"""AngularAdapter motivation probes on the existing HSTU encode path.

(a) Controlled single-token embedding update: the same unit direction and
    |Δe| are placed at different history recencies, then HSTU is re-run.
(b) Real embedding updates: keep only top-K history Δe (random / magnitude /
    magnitude+recency) and measure the fraction of full user-vector drift
    recovered relative to the fully-updated oracle.

Uses frozen HSTU checkpoints and real embedding-only walk caches. Does not
modify training, KV serving, or AngularAdapter weights.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.nn.functional as F

from modeling import pad_for_hstu  # noqa: E402
from run_seqcsv_visit_angle_sidecar import (  # noqa: E402
    DATASETS,
    _parse_int_list,
    apply_dataset_defaults,
    build_trainables,
    load_setup,
)

FIGURE_DIR = os.path.join(
    REPO_ROOT,
    "results",
    "paper_figures",
    "background_motivation",
    "adapter-motivation",
)
HOUR_NORM = math.log1p(24.0 * 31.0)
POSITIONS = (0, 1, 3, 7, 15, 31, 63, 127)
MAGNITUDES = (0.02, 0.04, 0.08, 0.12, 0.16, 0.24)
KS = (1, 2, 4, 8, 16, 32, 64, 128)
LONG_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768)
LONG_WINDOW = 1024
RECENCY_DIVISOR = 3_600_000.0
# Panel (a): last-token sensitivity is ~7–40× r=7. Catalog |Δe| is almost
# flat over history, so ||Δe|| * exp(-r/τ) collapses to nearest-first.
# The hybrid is: only look in the last RECENCY_WINDOW tokens, then take
# the largest |Δe| there.
RECENCY_WINDOW = 128
METHODS = ("recency", "magnitude", "mag_recency")
METHOD_LABELS = {
    "recency": r"Near $\rightarrow$ far",
    "magnitude": r"Largest $|\Delta e|$",
    "mag_recency": rf"Largest $|\Delta e|$ in last {RECENCY_WINDOW}",
}
VISIT_FRACS = (0.25, 0.50, 0.75, 1.00)
MIN_DELTA_NORM = 1e-6
MIN_FULL_ANGLE = 0.5
PAPER_DATASETS: Tuple[Dict[str, Any], ...] = (
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "dataset": "kuairand27k",
        "walk_cache": os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        ),
    },
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "dataset": "kuairec",
        "walk_cache": os.path.join(
            REPO_ROOT,
            "results/kuairec_embedding_only_kv/"
            "impact_ablation_u40_e12_v48/impact/walk_cache.pt",
        ),
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "dataset": "recflow",
        "walk_cache": os.path.join(
            REPO_ROOT,
            "results/recflow_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
        ),
    },
)


def repo_path(rel: str) -> str:
    if os.path.isabs(rel):
        return rel
    return os.path.join(REPO_ROOT, rel)


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cosine = (F.normalize(a.float(), dim=-1) * F.normalize(b.float(), dim=-1)).sum(-1)
    return torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def summarize(values: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "p5": float("nan"),
            "p10": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
            "n": 0,
        }
    return {
        "mean": float(arr.mean()),
        "p5": percentile(arr, 5),
        "p10": percentile(arr, 10),
        "p25": percentile(arr, 25),
        "p75": percentile(arr, 75),
        "p90": percentile(arr, 90),
        "p95": percentile(arr, 95),
        "p99": percentile(arr, 99),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def dummy_ids(lengths: torch.Tensor, width: int) -> torch.Tensor:
    positions = torch.arange(width, device=lengths.device).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    return valid.to(torch.long)


def history_width(model) -> int:
    return int(model._attn_mask.size(-1)) - 11


def pad_to_width(
    tensor: torch.Tensor, width: int, lengths: torch.Tensor
) -> torch.Tensor:
    current = int(tensor.size(1))
    if current == width:
        return tensor
    if current < width:
        extra = list(tensor.shape)
        extra[1] = width - current
        return torch.cat([tensor, tensor.new_zeros(*extra)], dim=1)
    keep = min(int(lengths.max().item()), width)
    out = tensor[:, :width] if keep >= width else tensor[:, current - keep : current - keep + width]
    lengths.clamp_(max=width)
    return out


def valid_mask(lengths: torch.Tensor, width: int) -> torch.Tensor:
    positions = torch.arange(width, device=lengths.device).view(1, -1)
    return positions < lengths.view(-1, 1)


def recency_index(lengths: torch.Tensor, recency: int) -> torch.Tensor:
    return (lengths - 1 - int(recency)).clamp_min(0)


def mean_token_delta(delta: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    valid = valid_mask(lengths, delta.shape[1]).to(delta.dtype)
    return (delta.norm(dim=-1) * valid).sum(dim=1) / lengths.float().clamp_min(1.0)


def timestamps_from_age(
    age: torch.Tensor,
    last_ts: torch.Tensor,
    lengths: torch.Tensor,
    recency_divisor: float,
) -> torch.Tensor:
    hours = torch.expm1(age[..., 1].float().clamp(min=0.0, max=4.0) * HOUR_NORM)
    ts = last_ts.float().view(-1, 1) - hours * float(recency_divisor)
    ts = ts.round().long().clamp(min=0)
    valid = valid_mask(lengths, age.size(1))
    return torch.where(valid, ts, torch.zeros_like(ts))


def load_frozen_model(dataset: str, device: torch.device):
    args = SimpleNamespace(
        dataset=dataset,
        seq_csv="",
        setup_json="",
        checkpoint="",
        output_dir="/tmp",
        dim=50,
        n_blocks=5,
        dropout=0.2,
        emb_lr=1e-4,
        num_negatives=512,
        max_seq_len=0,
        recency_divisor=0.0,
        n_train_users=8,
        n_eval_users=8,
        max_visits=32,
    )
    apply_dataset_defaults(args)
    _item2id, num_items, _users, _meta = load_setup(args.setup_json)
    model, _opt, _loss, _sampler = build_trainables(
        args, num_items, int(args.max_seq_len), device
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, args


@torch.no_grad()
def encode_rows(
    model,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    embeddings: torch.Tensor,
    device: torch.device,
    batch_size: int,
    ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    embeddings = embeddings.float()
    lengths = lengths.long().clone()
    timestamps = timestamps.long()
    width = history_width(model)
    embeddings = pad_to_width(embeddings, width, lengths)
    timestamps = pad_to_width(timestamps, width, lengths)
    if ids is not None:
        ids = pad_to_width(ids.long(), width, lengths)
    outs: List[torch.Tensor] = []
    n = int(embeddings.size(0))
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        leng = lengths[start:stop].to(device, non_blocking=True)
        emb = embeddings[start:stop].to(device, non_blocking=True)
        ts = timestamps[start:stop].to(device, non_blocking=True)
        if ids is None:
            row_ids = dummy_ids(leng, width)
        else:
            row_ids = ids[start:stop].to(device, non_blocking=True)
        padded_ids, padded_ts, padded_lengths = pad_for_hstu(row_ids, ts, leng, 11)
        padded_emb = emb.new_zeros(
            padded_ids.size(0), padded_ids.size(1), emb.size(-1)
        )
        padded_emb[:, :width] = emb
        users = model.encode(
            past_lengths=padded_lengths,
            past_ids=padded_ids,
            past_embeddings=padded_emb,
            past_payloads={"timestamps": padded_ts},
        )
        outs.append(F.normalize(users.float(), dim=-1).cpu())
    return torch.cat(outs, dim=0)


def pack_probe(
    tokens: torch.Tensor,
    delta: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    age_features: torch.Tensor,
    ids: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    width = max(int(lengths.max().item()), 1) if int(lengths.numel()) else 1
    payload = {
        "tokens": tokens[:, :width].contiguous().float(),
        "delta": delta[:, :width].contiguous().float(),
        "lengths": lengths.contiguous().long(),
        "timestamps": timestamps[:, :width].contiguous().long(),
        "age_features": age_features[:, :width].contiguous().float(),
    }
    if ids is not None:
        payload["ids"] = ids[:, :width].contiguous().long()
    return payload


def sample_eval_rows(
    data: Mapping[str, Any],
    n_sample: int,
    seed: int,
    min_len: int,
) -> torch.Tensor:
    visits = data["interaction_indices"].long()
    lengths = data["lengths"].long()
    max_visit = int(visits.max().item()) if int(visits.numel()) else 0
    targets = sorted(
        {max(1, int(round(max_visit * frac))) for frac in VISIT_FRACS}
    )
    picked: List[torch.Tensor] = []
    for visit in targets:
        mask = (visits == int(visit)) & (lengths >= int(min_len))
        idx = mask.nonzero(as_tuple=False).view(-1)
        if idx.numel():
            picked.append(idx)
    if not picked:
        mask = lengths >= int(min_len)
        idx = mask.nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            idx = (lengths >= max(16, int(min_len) // 2)).nonzero(as_tuple=False).view(-1)
        picked.append(idx)
    idx = torch.unique(torch.cat(picked))
    if int(idx.numel()) > n_sample:
        generator = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(idx.numel(), generator=generator)[:n_sample]
        idx = idx[perm]
    return idx.sort().values


def load_walk_probe(path: str, n_sample: int, seed: int, min_len: int) -> Dict[str, torch.Tensor]:
    print(f"loading walk cache {path}", flush=True)
    try:
        cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        cache = torch.load(path, map_location="cpu", weights_only=False)
    data = cache["eval_data"]
    idx = sample_eval_rows(data, n_sample, seed, min_len)
    tokens = data["tokens"][idx].float()
    delta = data["delta"][idx].float()
    lengths = data["lengths"][idx].long()
    age = data["age_features"][idx].float()
    last_ts = data["timestamps"][idx].long()
    if last_ts.dim() == 1:
        timestamps = timestamps_from_age(age, last_ts, lengths, RECENCY_DIVISOR)
    else:
        timestamps = last_ts[:, : tokens.size(1)].long()
    print(
        f"  sampled {int(idx.numel())} eval rows width={int(tokens.shape[1])} "
        f"mean_len={float(lengths.float().mean()):.1f} "
        f"mean||Δ||={float(mean_token_delta(delta, lengths).mean()):.4f} "
        f"visit=[{int(data['interaction_indices'][idx].min())},"
        f"{int(data['interaction_indices'][idx].max())}]",
        flush=True,
    )
    del cache, data
    gc.collect()
    return pack_probe(tokens, delta, lengths, timestamps, age)


def save_probe(path: str, probe: Mapping[str, torch.Tensor]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({key: value.cpu() for key, value in probe.items()}, path)
    print(f"saved probe {path}", flush=True)


def load_probe(path: str) -> Dict[str, torch.Tensor]:
    print(f"reusing probe {path}", flush=True)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {key: value for key, value in payload.items()}


def replay_now_table(
    initial_table: torch.Tensor,
    sparse_log: Sequence[Tuple[int, torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    table = initial_table.detach().float().clone()
    n_updates = 0
    for _uid, ids, values in sparse_log:
        table[ids.long()] = values.float()
        n_updates += 1
        if n_updates % 10000 == 0:
            print(f"  replayed {n_updates} sparse updates", flush=True)
    drift = (table - initial_table.float()).norm(dim=-1)
    print(
        f"  replayed {n_updates} sparse updates "
        f"mean||Δtable||={float(drift.mean()):.4f} "
        f"changed={(drift > MIN_DELTA_NORM).float().mean().item() * 100:.1f}% "
        f"of {int(table.size(0))} items",
        flush=True,
    )
    return table


def age_from_timestamps(timestamps: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    width = int(timestamps.size(1))
    positions = torch.arange(width).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    denom = (lengths - 1).clamp_min(1).float().view(-1, 1)
    position_age = (lengths.view(-1, 1) - 1 - positions).clamp_min(0).float() / denom
    last_idx = (lengths - 1).clamp_min(0)
    last_ts = timestamps[torch.arange(timestamps.size(0)), last_idx].float().view(-1, 1)
    hours = ((last_ts - timestamps.float()) / RECENCY_DIVISOR).clamp_min(0)
    hours = torch.log1p(hours) / HOUR_NORM
    return torch.stack(
        [position_age, hours.clamp(max=4.0), valid.float()],
        dim=-1,
    )


def load_long_user_windows(
    seq_csv: str,
    item2id: Mapping[int, int],
    *,
    window: int,
    n_sample: int,
    seed: int,
    restrict_users: Optional[Sequence[int]] = None,
    prefer_users: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    allowed = (
        {int(uid) for uid in restrict_users} if restrict_users is not None else None
    )
    prefer = {int(uid) for uid in prefer_users} if prefer_users is not None else set()
    print(
        f"loading length>={window} windows from {seq_csv} "
        f"(want {n_sample}, prefer={len(prefer)})",
        flush=True,
    )
    preferred: List[List[Tuple[int, int]]] = []
    others: List[List[Tuple[int, int]]] = []
    n_seen = 0
    n_long = 0
    with open(seq_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            n_seen += 1
            uid = int(row["user_id"])
            if allowed is not None and uid not in allowed:
                continue
            raw_ids = _parse_int_list(row["sequence_item_ids"])
            raw_ts = _parse_int_list(row["sequence_timestamps"])
            pairs = [
                (item2id[int(item_id)], int(timestamp))
                for item_id, timestamp in zip(raw_ids, raw_ts)
                if int(item_id) in item2id
            ]
            if len(pairs) < int(window):
                continue
            n_long += 1
            window_row = pairs[-int(window) :]
            if uid in prefer:
                preferred.append(window_row)
            else:
                others.append(window_row)
    rows = preferred + others
    print(
        f"  scanned={n_seen} long={n_long} preferred={len(preferred)} "
        f"others={len(others)}",
        flush=True,
    )
    if len(rows) < 8:
        raise RuntimeError(
            f"{seq_csv}: only {len(rows)} users with mapped length>={window}"
        )
    generator = torch.Generator().manual_seed(int(seed))
    if len(preferred) >= int(n_sample):
        perm = torch.randperm(len(preferred), generator=generator)[: int(n_sample)]
        rows = [preferred[int(i)] for i in perm.tolist()]
    elif len(rows) > int(n_sample):
        n_keep_other = int(n_sample) - len(preferred)
        perm = torch.randperm(len(others), generator=generator)[:n_keep_other]
        rows = preferred + [others[int(i)] for i in perm.tolist()]
    ids = torch.tensor(
        [[item for item, _ts in window_row] for window_row in rows],
        dtype=torch.long,
    )
    timestamps = torch.tensor(
        [[ts for _item, ts in window_row] for window_row in rows],
        dtype=torch.long,
    )
    lengths = torch.full((len(rows),), int(window), dtype=torch.long)
    print(
        f"  kept={int(ids.shape[0])} width={int(ids.shape[1])}",
        flush=True,
    )
    return ids, timestamps, lengths


def load_long_catalog_probe(
    spec: Mapping[str, Any],
    args: argparse.Namespace,
    window: int,
) -> Dict[str, torch.Tensor]:
    path = repo_path(spec["walk_cache"])
    print(f"loading catalog tables from {path}", flush=True)
    try:
        cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        cache = torch.load(path, map_location="cpu", weights_only=False)
    initial_table = cache["initial_table"].float()
    sparse_log = cache["sparse_log"]
    eval_users = [int(uid) for uid in cache.get("eval_users", [])]
    del cache
    gc.collect()
    now_table = replay_now_table(initial_table, sparse_log)
    del sparse_log
    gc.collect()

    ns = SimpleNamespace(
        dataset=spec["dataset"],
        seq_csv="",
        setup_json="",
        checkpoint="",
        output_dir="/tmp",
        dim=50,
        n_blocks=5,
        dropout=0.2,
        emb_lr=1e-4,
        num_negatives=512,
        max_seq_len=0,
        recency_divisor=0.0,
        n_train_users=8,
        n_eval_users=8,
        max_visits=32,
    )
    apply_dataset_defaults(ns)
    item2id, _num_items, setup_users, _meta = load_setup(ns.setup_json)
    ids, timestamps, lengths = load_long_user_windows(
        ns.seq_csv,
        item2id,
        window=int(window),
        n_sample=int(args.n_sample),
        seed=int(args.seed),
        restrict_users=setup_users or None,
        prefer_users=eval_users,
    )
    safe = ids.clamp(min=0, max=now_table.size(0) - 1)
    tokens = now_table[safe]
    delta = tokens - initial_table[safe]
    age = age_from_timestamps(timestamps, lengths)
    changed = (delta.norm(dim=-1) > MIN_DELTA_NORM) & valid_mask(lengths, delta.size(1))
    print(
        f"  long catalog probe n={int(tokens.size(0))} width={int(tokens.size(1))} "
        f"mean||Δ||={float(mean_token_delta(delta, lengths).mean()):.4f} "
        f"mean_n_changed={float(changed.sum(dim=1).float().mean()):.1f}",
        flush=True,
    )
    del now_table, initial_table
    gc.collect()
    return pack_probe(tokens, delta, lengths, timestamps, age, ids=ids)


def collect_probe(spec: Mapping[str, Any], args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    requested = int(getattr(args, "long_window", 0) or 0)
    dataset_max = int(DATASETS[spec["dataset"]]["max_seq_len"])
    window = min(requested, dataset_max) if requested > 0 else 0
    if window > 0:
        probe_path = os.path.join(FIGURE_DIR, "probes", f"{spec['key']}_long{window}.pt")
        if args.reuse_probe and os.path.isfile(probe_path):
            return load_probe(probe_path)
        probe = load_long_catalog_probe(spec, args, window)
        save_probe(probe_path, probe)
        return probe
    probe_path = os.path.join(FIGURE_DIR, "probes", f"{spec['key']}.pt")
    if args.reuse_probe and os.path.isfile(probe_path):
        return load_probe(probe_path)
    probe = load_walk_probe(
        repo_path(spec["walk_cache"]), args.n_sample, args.seed, args.min_len
    )
    save_probe(probe_path, probe)
    return probe


def fixed_direction(
    delta: torch.Tensor, lengths: torch.Tensor, seed: int
) -> torch.Tensor:
    """One unit vector per user: mean real Δe, else a seeded random direction."""
    width = int(delta.size(1))
    valid = valid_mask(lengths, width).to(delta.dtype).unsqueeze(-1)
    mean_vec = (delta * valid).sum(dim=1) / lengths.float().clamp_min(1.0).unsqueeze(-1)
    mean_norm = mean_vec.norm(dim=-1, keepdim=True)
    generator = torch.Generator().manual_seed(int(seed))
    fallback = F.normalize(torch.randn(delta.size(0), delta.size(-1), generator=generator), dim=-1)
    direction = torch.where(mean_norm > 1e-6, mean_vec, fallback)
    return F.normalize(direction.float(), dim=-1)


def rank_scores(
    delta: torch.Tensor,
    age_features: torch.Tensor,
    lengths: torch.Tensor,
    method: str,
    generator: torch.Generator,
) -> torch.Tensor:
    norms = delta.float().norm(dim=-1)
    changed = valid_mask(lengths, delta.size(1)) & (norms > MIN_DELTA_NORM)
    recency_bonus = (1.0 - age_features[..., 0].float()).clamp(min=0.0, max=1.0)
    recency = (
        lengths.view(-1, 1) - 1 - torch.arange(norms.size(1)).view(1, -1)
    ).clamp(min=0).float()
    if method == "random":
        score = torch.rand(norms.shape, generator=generator)
    elif method == "recency":
        # Nearest token first. Oldest still scores 0 so topk keeps it.
        score = recency_bonus
    elif method == "magnitude":
        score = norms
    elif method == "mag_recency":
        score = norms.masked_fill(recency >= float(RECENCY_WINDOW), -1.0)
    else:
        raise ValueError(method)
    return score.masked_fill(~changed, -1.0)


def topk_mask(score: torch.Tensor, k: int) -> torch.Tensor:
    width = int(score.size(1))
    k_eff = min(max(int(k), 1), width)
    top_score, positions = score.topk(k_eff, dim=1)
    valid = top_score >= 0.0
    mask = torch.zeros_like(score, dtype=torch.float32)
    mask.scatter_(1, positions, valid.to(mask.dtype))
    return mask


def run_heatmap(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    positions: Sequence[int],
    magnitudes: Sequence[float],
    seed: int,
) -> Dict[str, Any]:
    birth = probe["tokens"] - probe["delta"]
    lengths = probe["lengths"]
    ids = probe.get("ids")
    direction = fixed_direction(probe["delta"], lengths, seed)
    u0 = encode_rows(
        model, lengths, probe["timestamps"], birth, device, batch_size, ids=ids
    )
    angle = []
    p25 = []
    p75 = []
    counts = []
    for recency in positions:
        keep = lengths > int(recency)
        n_keep = int(keep.sum())
        row_ang: List[float] = []
        row_lo: List[float] = []
        row_hi: List[float] = []
        row_n: List[int] = []
        if n_keep < 8:
            print(f"  pos r={recency}: skip n={n_keep}", flush=True)
            for _mag in magnitudes:
                row_ang.append(float("nan"))
                row_lo.append(float("nan"))
                row_hi.append(float("nan"))
                row_n.append(0)
            angle.append(row_ang)
            p25.append(row_lo)
            p75.append(row_hi)
            counts.append(row_n)
            continue
        idx = keep.nonzero(as_tuple=False).view(-1)
        sub_len = lengths[idx]
        sub_ts = probe["timestamps"][idx]
        sub_birth = birth[idx]
        sub_dir = direction[idx]
        sub_ids = None if ids is None else ids[idx]
        sub_u0 = u0[idx]
        pos = recency_index(sub_len, recency)
        batch = torch.arange(int(idx.numel()))
        for mag in magnitudes:
            hybrid = sub_birth.clone()
            hybrid[batch, pos] = hybrid[batch, pos] + float(mag) * sub_dir
            users = encode_rows(
                model, sub_len, sub_ts, hybrid, device, batch_size, ids=sub_ids
            )
            angles = angle_deg(users, sub_u0).numpy()
            stats = summarize(angles)
            row_ang.append(stats["mean"])
            row_lo.append(stats["p25"])
            row_hi.append(stats["p75"])
            row_n.append(stats["n"])
            print(
                f"  pos r={recency} |Δe|={mag:.2f} "
                f"angle={stats['mean']:.3f} n={stats['n']}",
                flush=True,
            )
        angle.append(row_ang)
        p25.append(row_lo)
        p75.append(row_hi)
        counts.append(row_n)
    return {
        "positions": [int(v) for v in positions],
        "magnitudes": [float(v) for v in magnitudes],
        "angle": angle,
        "p25": p25,
        "p75": p75,
        "n": counts,
    }


def run_recovery(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    ks: Sequence[int],
    seed: int,
) -> Dict[str, Any]:
    birth = probe["tokens"] - probe["delta"]
    lengths = probe["lengths"]
    ids = probe.get("ids")
    u_stale = encode_rows(
        model, lengths, probe["timestamps"], birth, device, batch_size, ids=ids
    )
    u_full = encode_rows(
        model,
        lengths,
        probe["timestamps"],
        probe["tokens"],
        device,
        batch_size,
        ids=ids,
    )
    full = angle_deg(u_stale, u_full)
    keep = full >= float(MIN_FULL_ANGLE)
    n_keep = int(keep.sum())
    if n_keep < 8:
        raise RuntimeError(f"too few users with full drift >= {MIN_FULL_ANGLE} deg")
    idx = keep.nonzero(as_tuple=False).view(-1)
    sub = {
        "lengths": lengths[idx],
        "timestamps": probe["timestamps"][idx],
        "delta": probe["delta"][idx],
        "age_features": probe["age_features"][idx],
        "ids": None if ids is None else ids[idx],
    }
    sub_birth = birth[idx]
    sub_stale = u_stale[idx]
    sub_full_u = u_full[idx]
    sub_full = full[idx]
    changed = (
        valid_mask(sub["lengths"], sub["delta"].size(1))
        & (sub["delta"].norm(dim=-1) > MIN_DELTA_NORM)
    )
    n_changed = changed.sum(dim=1).float()
    print(
        f"  recovery users={n_keep}/{int(full.numel())} "
        f"full_angle={float(sub_full.mean()):.3f} "
        f"mean_n_changed={float(n_changed.mean()):.1f}",
        flush=True,
    )
    methods: Dict[str, Any] = {}
    for method in METHODS:
        generator = torch.Generator().manual_seed(int(seed) + 17 * (METHODS.index(method) + 1))
        score = rank_scores(
            sub["delta"], sub["age_features"], sub["lengths"], method, generator
        )
        xs: List[int] = []
        recovered: List[float] = []
        p5: List[float] = []
        p10: List[float] = []
        lo: List[float] = []
        hi: List[float] = []
        p90: List[float] = []
        p95: List[float] = []
        p99: List[float] = []
        vmax: List[float] = []
        captured: List[float] = []
        remain: List[float] = []
        for k in ks:
            mask = topk_mask(score, int(k)).unsqueeze(-1)
            hybrid = sub_birth + sub["delta"] * mask
            users = encode_rows(
                model,
                sub["lengths"],
                sub["timestamps"],
                hybrid,
                device,
                batch_size,
                ids=sub["ids"],
            )
            remain_ang = angle_deg(users, sub_full_u)
            recov = (1.0 - remain_ang / sub_full.clamp_min(1e-4)).numpy()
            capt = (angle_deg(users, sub_stale) / sub_full.clamp_min(1e-4)).numpy()
            stats = summarize(recov)
            cap_stats = summarize(capt)
            rem_stats = summarize(remain_ang.numpy())
            xs.append(int(k))
            recovered.append(stats["mean"])
            p5.append(stats["p5"])
            p10.append(stats["p10"])
            lo.append(stats["p25"])
            hi.append(stats["p75"])
            p90.append(stats["p90"])
            p95.append(stats["p95"])
            p99.append(stats["p99"])
            vmax.append(stats["max"])
            captured.append(cap_stats["mean"])
            remain.append(rem_stats["mean"])
            print(
                f"  {method} K={k} recovered={stats['mean']:.3f} "
                f"p10={stats['p10']:.3f} p90={stats['p90']:.3f} "
                f"remain={rem_stats['mean']:.3f}° n={stats['n']}",
                flush=True,
            )
        methods[method] = {
            "label": METHOD_LABELS[method],
            "k": xs,
            "recovered": recovered,
            "p5": p5,
            "p10": p10,
            "p25": lo,
            "p75": hi,
            "p90": p90,
            "p95": p95,
            "p99": p99,
            "max": vmax,
            "captured": captured,
            "remain_angle": remain,
        }
    return {
        "n": n_keep,
        "mean_full_angle": float(sub_full.mean()),
        "mean_n_changed": float(n_changed.mean()),
        "min_full_angle": float(MIN_FULL_ANGLE),
        "methods": methods,
    }


def run_dataset(
    spec: Mapping[str, Any],
    probe: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== {spec['key']} on {device} ===", flush=True)
    model, _cfg = load_frozen_model(spec["dataset"], device)
    max_len = int(probe["lengths"].max().item())
    positions = [int(p) for p in args.positions if int(p) < max_len]
    if not positions:
        raise RuntimeError(f"{spec['key']}: no positions fit max_len={max_len}")
    heatmap = None
    recovery = None
    with torch.inference_mode():
        if args.phase in ("all", "heatmap"):
            print(f"--- {spec['key']} position x magnitude ---", flush=True)
            heatmap = run_heatmap(
                model,
                probe,
                device,
                args.batch_size,
                positions,
                args.magnitudes,
                args.seed,
            )
        if args.phase in ("all", "recovery"):
            print(f"--- {spec['key']} top-K recovery ---", flush=True)
            recovery = run_recovery(
                model,
                probe,
                device,
                args.batch_size,
                args.ks,
                args.seed,
            )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "key": spec["key"],
        "label": spec["label"],
        "n": int(probe["lengths"].shape[0]),
        "mean_length": float(probe["lengths"].float().mean()),
        "max_length": max_len,
        "mean_delta": float(mean_token_delta(probe["delta"], probe["lengths"]).mean()),
        "heatmap": heatmap,
        "recovery": recovery,
        "walk_cache": os.path.relpath(spec["walk_cache"], REPO_ROOT),
        "source": (
            f"catalog_replay_l{min(int(args.long_window), int(DATASETS[spec['dataset']]['max_seq_len']))}"
            if int(getattr(args, "long_window", 0) or 0) > 0
            else "walk_cache"
        ),
    }


def parse_float_list(raw: str) -> List[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def parse_int_list(raw: str) -> List[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260930)
    result.add_argument("--batch-size", type=int, default=16)
    result.add_argument("--n-sample", type=int, default=128)
    result.add_argument("--min-len", type=int, default=128)
    result.add_argument("--reuse-probe", action="store_true", default=True)
    result.add_argument("--rebuild-probe", action="store_true")
    result.add_argument("--datasets", default="kuairand,kuairec,recflow")
    result.add_argument(
        "--phase",
        default="all",
        choices=("all", "heatmap", "recovery", "probe"),
    )
    result.add_argument(
        "--positions",
        default=",".join(str(v) for v in POSITIONS),
    )
    result.add_argument(
        "--magnitudes",
        default=",".join(str(v) for v in MAGNITUDES),
    )
    result.add_argument("--ks", default=",".join(str(v) for v in KS))
    result.add_argument(
        "--long-window",
        type=int,
        default=0,
        help="If >0, apply walk catalog drift to last-N CSV histories (KuaiRand/RecFlow L=1024)",
    )
    result.add_argument(
        "--quick",
        action="store_true",
        help="Small smoke settings: 32 users, 4 positions, 3 mags, 4 Ks",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if args.rebuild_probe:
        args.reuse_probe = False
    if args.quick:
        args.n_sample = min(int(args.n_sample), 32)
        args.min_len = min(int(args.min_len), 64)
        args.positions = "0,7,31,63"
        args.magnitudes = "0.04,0.08,0.16"
        args.ks = "1,4,16,64"
        args.batch_size = min(int(args.batch_size), 8)
    args.positions = parse_int_list(args.positions)
    args.magnitudes = parse_float_list(args.magnitudes)
    args.ks = parse_int_list(args.ks)
    if int(args.long_window) > 0:
        args.min_len = max(int(args.min_len), int(args.long_window))
        if args.ks == list(KS):
            args.ks = list(LONG_KS)

    def dump_payload() -> Dict[str, Any]:
        return {
            "protocol": {
                "positions": args.positions,
                "magnitudes": args.magnitudes,
                "ks": args.ks,
                "n_sample": args.n_sample,
                "min_len": args.min_len,
                "long_window": int(args.long_window),
                "min_full_angle": MIN_FULL_ANGLE,
                "ranking": {
                    "recency": "history position near → far among changed items",
                    "magnitude": "largest ||Δe|| anywhere in the history",
                    "mag_recency": f"largest ||Δe|| among the last {RECENCY_WINDOW} tokens",
                    "recency_window": RECENCY_WINDOW,
                },
            },
            "series": [
                by_key[row["key"]]
                for row in PAPER_DATASETS
                if row["key"] in by_key
            ],
        }

    os.makedirs(os.path.join(FIGURE_DIR, "probes"), exist_ok=True)
    wanted = {name.strip() for name in args.datasets.split(",") if name.strip()}
    existing: Dict[str, Dict[str, Any]] = {}
    out = os.path.join(FIGURE_DIR, "data.json")
    if os.path.isfile(out):
        with open(out) as handle:
            payload = json.load(handle)
        for item in payload.get("series", []):
            existing[item["key"]] = item
    by_key: Dict[str, Dict[str, Any]] = dict(existing)
    for spec in PAPER_DATASETS:
        if spec["key"] not in wanted:
            continue
        probe = collect_probe(spec, args)
        if args.phase == "probe":
            by_key[spec["key"]] = {
                "key": spec["key"],
                "label": spec["label"],
                "n": int(probe["lengths"].shape[0]),
                "mean_length": float(probe["lengths"].float().mean()),
                "mean_delta": float(
                    mean_token_delta(probe["delta"], probe["lengths"]).mean()
                ),
                "heatmap": existing.get(spec["key"], {}).get("heatmap"),
                "recovery": existing.get(spec["key"], {}).get("recovery"),
            }
            continue
        item = run_dataset(spec, probe, args)
        prev = existing.get(spec["key"], {})
        if item.get("heatmap") is None:
            item["heatmap"] = prev.get("heatmap")
        if item.get("recovery") is None:
            item["recovery"] = prev.get("recovery")
        by_key[spec["key"]] = item
        with open(out, "w") as handle:
            json.dump(dump_payload(), handle, indent=2)
        print(out, flush=True)
    series = dump_payload()["series"]
    if not series:
        raise RuntimeError("no datasets ran")
    with open(out, "w") as handle:
        json.dump(dump_payload(), handle, indent=2)
    print(out, flush=True)


if __name__ == "__main__":
    main()
