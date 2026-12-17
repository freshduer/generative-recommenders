#!/usr/bin/env python3
"""Causal probes: why the skip path uses attention and a mean over Δ.

  A) Position ranges — same equalized Δ on every token in a recency
     band, on length-1024 histories (far bands are many tokens).
  B) Aggregators — last-token Δ vs broadcasting the sequence-mean Δ
     vs the real per-token Δ (serving-time births).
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

from modeling import freeze_dense_train_embeddings, pad_for_hstu  # noqa: E402
from run_seqcsv_visit_angle_sidecar import (  # noqa: E402
    DATASETS,
    _parse_int_list,
    apply_dataset_defaults,
    build_trainables,
    load_last_window,
    load_setup,
)
from run_visit_angle import make_example, select_users, train_one_click  # noqa: E402
from run_visit_angle_sidecar import split_users  # noqa: E402

FIGURE_DIR = os.path.join(
    REPO_ROOT, "results", "paper_figures", "background_motivation", "delta-pos-mag"
)
HOUR_NORM = math.log1p(24.0 * 31.0)
MAG_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
RECENCIES = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128)
LAST_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
VISIT_TARGETS = (50, 100, 150, 200)
LONG_WINDOW = 1024
LONG_POOL = 160
POSITION_RANGES: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 4),
    (4, 16),
    (16, 64),
    (64, 128),
    (128, 512),
    (512, 1024),
)

PAPER_DATASETS: Tuple[Dict[str, Any], ...] = (
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "dataset": "kuairec",
        "source": "emb_only",
        "walk_cache": "",
        "prefill_len": 64,
        "max_visits": 128,
        "n_train": 40,
        "n_eval": 40,
        "emb_steps": 1200,
        "target_delta": 0.08,
        "emb_lr": 3e-4,
    },
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "dataset": "kuairand27k",
        "source": "walk_cache",
        "walk_cache": (
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "dataset": "recflow",
        "source": "walk_cache",
        "walk_cache": (
            "results/recflow_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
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


def summarize(angles: np.ndarray) -> Dict[str, float]:
    return {
        "angle": float(angles.mean()),
        "p25": percentile(angles, 25),
        "p75": percentile(angles, 75),
        "n": int(angles.size),
    }


def dummy_ids(lengths: torch.Tensor, width: int) -> torch.Tensor:
    positions = torch.arange(width, device=lengths.device).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    return valid.to(torch.long)


def history_width(model) -> int:
    return int(model._attn_mask.size(-1)) - 11


def _interpolate_rows(weight: torch.Tensor, new_n: int) -> torch.Tensor:
    old_n = int(weight.size(0))
    if new_n == old_n:
        return weight
    if weight.dim() == 1:
        src = weight.view(1, 1, -1)
        return F.interpolate(src, size=int(new_n), mode="linear", align_corners=True).view(-1)
    src = weight.transpose(0, 1).unsqueeze(0)
    out = F.interpolate(src, size=int(new_n), mode="linear", align_corners=True)
    return out.squeeze(0).transpose(0, 1)


def expand_model_to_history(model, width: int, device: torch.device) -> None:
    """Grow pos-emb / attn mask / relative bias so history of `width` encodes."""
    need = int(width) + 11
    preproc = getattr(model, "_input_features_preproc", None)
    pos = getattr(preproc, "_pos_emb", None) if preproc is not None else None
    if pos is not None and int(pos.num_embeddings) < need:
        new_w = _interpolate_rows(pos.weight.data, need)
        new_emb = torch.nn.Embedding(need, int(pos.embedding_dim)).to(device)
        new_emb.weight.data.copy_(new_w.to(device=device, dtype=new_emb.weight.dtype))
        preproc._pos_emb = new_emb
        print(f"  expanded pos_emb {pos.num_embeddings} -> {need}", flush=True)
    if int(model._attn_mask.size(-1)) < need:
        model._attn_mask = torch.triu(
            torch.ones((need, need), dtype=torch.bool, device=device),
            diagonal=1,
        )
    for layer in model._hstu._attention_layers:
        bias = getattr(layer, "_rel_attn_bias", None)
        if bias is None:
            continue
        if int(getattr(bias, "_max_seq_len", 0)) >= need:
            continue
        pos_w = getattr(bias, "_pos_w", None)
        if pos_w is not None:
            new_w = _interpolate_rows(pos_w.data, 2 * need - 1)
            bias._pos_w = torch.nn.Parameter(
                new_w.to(device=pos_w.device, dtype=pos_w.dtype)
            )
        bias._max_seq_len = need
        print(f"  expanded rel bias -> {need}", flush=True)


def recency_range_mask(
    lengths: torch.Tensor, width: int, low: int, high: int
) -> torch.Tensor:
    positions = torch.arange(width).view(1, -1)
    recency = lengths.view(-1, 1) - 1 - positions
    valid = positions < lengths.view(-1, 1)
    return valid & (recency >= int(low)) & (recency < int(high))


def range_label(low: int, high: int) -> str:
    if int(high) == int(low) + 1:
        return str(int(low))
    return f"{int(low)}–{int(high) - 1}"


def synthetic_equalized_delta(
    embeddings: torch.Tensor, lengths: torch.Tensor, mag: float
) -> torch.Tensor:
    positions = torch.arange(embeddings.shape[1]).view(1, -1)
    valid = (positions < lengths.view(-1, 1)).to(embeddings.dtype).unsqueeze(-1)
    mean_vec = (embeddings * valid).sum(dim=1) / lengths.float().clamp_min(1.0).unsqueeze(
        -1
    )
    return F.normalize(mean_vec.float(), dim=-1) * float(mag)


def pad_history(
    tensor: torch.Tensor,
    width: int,
    lengths: torch.Tensor,
) -> torch.Tensor:
    current = int(tensor.size(1))
    if current == width:
        return tensor
    if current < width:
        extra = list(tensor.shape)
        extra[1] = width - current
        return torch.cat([tensor, tensor.new_zeros(*extra)], dim=1)
    keep = min(int(lengths.max().item()), width)
    start = current - keep
    out = tensor[:, start:start + width]
    lengths.clamp_(max=width)
    return out


@torch.no_grad()
def encode_hybrid(
    model,
    embeddings: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    ids: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    embeddings = embeddings.float().to(device)
    lengths = lengths.long().to(device).clone()
    timestamps = timestamps.long().to(device)
    hist = history_width(model)
    embeddings = pad_history(embeddings, hist, lengths)
    timestamps = pad_history(timestamps, hist, lengths)
    if ids is None:
        ids = dummy_ids(lengths, hist)
    else:
        ids = pad_history(ids.long().to(device), hist, lengths)
    padded_ids, padded_ts, padded_lengths = pad_for_hstu(ids, timestamps, lengths, 11)
    padded_emb = embeddings.new_zeros(
        padded_ids.size(0), padded_ids.size(1), embeddings.size(-1)
    )
    padded_emb[:, : embeddings.size(1)] = embeddings
    users = model.encode(
        past_lengths=padded_lengths,
        past_ids=padded_ids,
        past_embeddings=padded_emb,
        past_payloads={"timestamps": padded_ts},
    )
    return F.normalize(users.float(), dim=-1)


def timestamps_from_age(
    age: torch.Tensor,
    last_ts: torch.Tensor,
    lengths: torch.Tensor,
    recency_divisor: float,
) -> torch.Tensor:
    hours = torch.expm1(age[..., 1].float().clamp(min=0.0, max=4.0) * HOUR_NORM)
    ts = last_ts.float().view(-1, 1) - hours * float(recency_divisor)
    ts = ts.round().long().clamp(min=0)
    positions = torch.arange(age.size(1)).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    return torch.where(valid, ts, torch.zeros_like(ts))


def encode_rows(
    model,
    probe: Mapping[str, torch.Tensor],
    embeddings: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    outs: List[torch.Tensor] = []
    n = int(embeddings.shape[0])
    ids = probe.get("ids")
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        row_ids = None if ids is None else ids[start:stop]
        outs.append(
            encode_hybrid(
                model,
                embeddings[start:stop],
                probe["lengths"][start:stop],
                probe["timestamps"][start:stop],
                row_ids,
                device,
            ).cpu()
        )
    return torch.cat(outs, dim=0)


def mean_token_delta(delta: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(delta.shape[1]).view(1, -1)
    valid = (positions < lengths.view(-1, 1)).to(delta.dtype)
    return (delta.norm(dim=-1) * valid).sum(dim=1) / lengths.float().clamp_min(1.0)


def equalized_probe_delta(delta: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Same L2 as mean per-token ||Δ||, one direction per sequence."""
    positions = torch.arange(delta.shape[1]).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    mag = mean_token_delta(delta, lengths).clamp_min(1e-8)
    valid_f = valid.to(delta.dtype).unsqueeze(-1)
    mean_vec = (delta * valid_f).sum(dim=1) / lengths.float().clamp_min(1.0).unsqueeze(-1)
    mean_norm = mean_vec.norm(dim=-1, keepdim=True)
    fallback = delta.norm(dim=-1).argmax(dim=1)
    batch = torch.arange(delta.shape[0])
    peak = delta[batch, fallback]
    direction = torch.where(mean_norm > 1e-6, mean_vec, peak)
    return F.normalize(direction.float(), dim=-1) * mag.unsqueeze(-1)


def recency_index(lengths: torch.Tensor, recency: int) -> torch.Tensor:
    return (lengths - 1 - int(recency)).clamp_min(0)


def load_frozen_model(dataset: str, device: torch.device):
    spec = DATASETS[dataset]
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
    item2id, num_items, _users, _meta = load_setup(args.setup_json)
    model, _opt, _loss, _sampler = build_trainables(
        args, num_items, int(args.max_seq_len), device
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, args, item2id, num_items


def pack_probe(
    tokens: torch.Tensor,
    delta: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    ids: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    width = int(lengths.max().item()) if int(lengths.numel()) else 1
    payload: Dict[str, torch.Tensor] = {
        "tokens": tokens[:, :width].contiguous().float(),
        "delta": delta[:, :width].contiguous().float(),
        "lengths": lengths.contiguous().long(),
        "timestamps": timestamps[:, :width].contiguous().long(),
    }
    if ids is not None:
        payload["ids"] = ids[:, :width].contiguous().long()
    return payload


def sample_walk_rows(
    data: Mapping[str, Any],
    n_sample: int,
    seed: int,
) -> torch.Tensor:
    visits = data["interaction_indices"].long()
    lengths = data["lengths"].long()
    tokens = data.get("tokens")
    if tokens is None:
        raise RuntimeError("walk cache is missing per-position tokens")
    picked: List[torch.Tensor] = []
    for visit in VISIT_TARGETS:
        mask = (visits == int(visit)) & (lengths >= 64)
        idx = mask.nonzero(as_tuple=False).view(-1)
        if idx.numel():
            picked.append(idx)
    if not picked:
        mask = (visits >= 32) & (lengths >= 64)
        idx = mask.nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            idx = (lengths >= 32).nonzero(as_tuple=False).view(-1)
        picked.append(idx)
    idx = torch.unique(torch.cat(picked))
    if int(idx.numel()) > n_sample:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(idx.numel(), generator=g)[:n_sample]
        idx = idx[perm]
    return idx.sort().values


def probe_from_walk_cache(path: str, n_sample: int, seed: int) -> Dict[str, torch.Tensor]:
    print(f"loading walk cache {path}", flush=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    data = cache["eval_data"]
    idx = sample_walk_rows(data, n_sample, seed)
    tokens = data["tokens"][idx].float()
    delta = data["delta"][idx].float()
    lengths = data["lengths"][idx].long()
    age = data["age_features"][idx].float()
    last_ts = data["timestamps"][idx].long()
    timestamps = timestamps_from_age(age, last_ts, lengths, 3_600_000.0)
    print(
        f"  sampled {int(idx.numel())} eval rows "
        f"width={int(tokens.shape[1])} mean_len={float(lengths.float().mean()):.1f} "
        f"mean||Δ||={float(mean_token_delta(delta, lengths).mean()):.4f}",
        flush=True,
    )
    del cache, data
    gc.collect()
    return pack_probe(tokens, delta, lengths, timestamps, ids=None)


def probe_from_emb_only(spec: Mapping[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    dataset = str(spec["dataset"])
    args = SimpleNamespace(
        dataset=dataset,
        seq_csv="",
        setup_json="",
        checkpoint="",
        output_dir="/tmp",
        dim=50,
        n_blocks=5,
        dropout=0.2,
        emb_lr=float(spec.get("emb_lr", 3e-4)),
        num_negatives=512,
        max_seq_len=0,
        recency_divisor=0.0,
        n_train_users=int(spec["n_train"]),
        n_eval_users=int(spec["n_eval"]),
        max_visits=int(spec["max_visits"]),
        prefill_len=int(spec["prefill_len"]),
        seed=20260815,
        device=str(device),
    )
    apply_dataset_defaults(args)
    item2id, num_items, setup_users, _meta = load_setup(args.setup_json)
    restrict = setup_users or None
    anchor, online = load_last_window(
        args.seq_csv,
        item2id,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        restrict_users=restrict,
    )
    n_need = args.n_train_users + args.n_eval_users
    ranked = None
    for visits in (args.max_visits, 64, 32, 16):
        prefill = min(int(args.prefill_len), 32 if visits < 32 else int(args.prefill_len))
        try:
            ranked = select_users(
                anchor,
                online,
                prefill_len=prefill,
                max_visits=int(visits),
                n_users=n_need,
            )
            args.max_visits = int(visits)
            args.prefill_len = int(prefill)
            break
        except RuntimeError as exc:
            print(f"  select_users visits={visits} failed: {exc}", flush=True)
    if ranked is None:
        raise RuntimeError("kuairec: not enough long sequences for the probe")
    train_users, eval_users = split_users(
        ranked,
        n_train=args.n_train_users,
        n_eval=args.n_eval_users,
        seed=args.seed,
        pinned=ranked[: min(8, args.n_eval_users)],
    )
    model, optimizer, loss_module, sampler = build_trainables(
        args, num_items, int(args.max_seq_len), device
    )
    table = model._embedding_module._item_emb.weight
    e0 = table.detach().float().cpu().clone()
    freeze_dense_train_embeddings(model)
    events: List[Tuple[int, int, int, List[Tuple[int, int]]]] = []
    for uid in train_users:
        hist = list(anchor[uid][-args.prefill_len :])
        for item_id, timestamp in online[uid][: args.max_visits]:
            events.append((int(timestamp), int(uid), int(item_id), list(hist)))
            hist.append((int(item_id), int(timestamp)))
    events.sort(key=lambda row: row[0])
    target_delta = float(spec["target_delta"])
    max_steps = int(spec["emb_steps"])
    steps = 0
    print(
        f"kuairec emb-only train_users={len(train_users)} "
        f"eval_users={len(eval_users)} events={len(events)}",
        flush=True,
    )
    for _timestamp, uid, item_id, hist in events:
        if steps >= max_steps:
            break
        example = make_example(uid, item_id, hist, int(args.max_seq_len))
        if example is None:
            continue
        train_one_click(
            model, optimizer, loss_module, sampler, example, int(args.max_seq_len), device
        )
        steps += 1
        if steps % 200 == 0 or steps == max_steps:
            with torch.no_grad():
                mean_d = float((table.detach().float().cpu() - e0).norm(dim=-1).mean())
            print(f"  step {steps} table_mean||Δ||={mean_d:.4f}", flush=True)
            if mean_d >= target_delta and steps >= 400:
                break
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    et = table.detach().float().cpu()
    del model, optimizer, loss_module, sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows_ids: List[torch.Tensor] = []
    rows_ts: List[torch.Tensor] = []
    rows_len: List[int] = []
    max_seq = int(args.max_seq_len)
    for uid in eval_users:
        hist = list(anchor[uid][-args.prefill_len :]) + list(online[uid][: args.max_visits])
        for keep in (len(hist) // 2, len(hist)):
            keep = min(max(keep, 48), len(hist), max_seq)
            if keep < 48:
                continue
            chunk = hist[-keep:]
            ids = torch.zeros(max_seq, dtype=torch.long)
            ts = torch.zeros(max_seq, dtype=torch.long)
            ids[:keep] = torch.tensor([item for item, _ in chunk], dtype=torch.long)
            ts[:keep] = torch.tensor([stamp for _, stamp in chunk], dtype=torch.long)
            rows_ids.append(ids)
            rows_ts.append(ts)
            rows_len.append(keep)
    ids = torch.stack(rows_ids)
    timestamps = torch.stack(rows_ts)
    lengths = torch.tensor(rows_len, dtype=torch.long)
    tokens = torch.zeros(ids.size(0), max_seq, et.size(-1))
    delta = torch.zeros_like(tokens)
    for i, length in enumerate(rows_len):
        item_ids = ids[i, :length]
        now = et[item_ids]
        birth = e0[item_ids]
        tokens[i, :length] = now
        delta[i, :length] = now - birth
    print(
        f"  kuairec probe n={int(ids.shape[0])} mean_len={float(lengths.float().mean()):.1f} "
        f"mean||Δ||={float(mean_token_delta(delta, lengths).mean()):.4f}",
        flush=True,
    )
    return pack_probe(tokens, delta, lengths, timestamps, ids=ids)


def save_probe(path: str, probe: Mapping[str, torch.Tensor]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({key: value.cpu() for key, value in probe.items()}, path)
    print(f"saved probe {path}", flush=True)


def load_probe(path: str) -> Dict[str, torch.Tensor]:
    print(f"reusing probe {path}", flush=True)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {key: value for key, value in payload.items()}


def run_magnitude(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Dict[str, List[float]]:
    birth = probe["tokens"] - probe["delta"]
    u0 = encode_rows(model, probe, birth, device, batch_size)
    xs: List[float] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    for alpha in MAG_ALPHAS:
        hybrid = birth + float(alpha) * probe["delta"]
        users = encode_rows(model, probe, hybrid, device, batch_size)
        angles = angle_deg(users, u0).numpy()
        stats = summarize(angles)
        mean_d = float((mean_token_delta(probe["delta"], probe["lengths"]) * float(alpha)).mean())
        xs.append(mean_d)
        ys.append(stats["angle"])
        lo.append(stats["p25"])
        hi.append(stats["p75"])
        print(
            f"  mag α={alpha:.2f} mean||Δ||={mean_d:.4f} "
            f"angle={stats['angle']:.3f} n={stats['n']}",
            flush=True,
        )
    return {
        "alpha": [float(a) for a in MAG_ALPHAS],
        "delta": xs,
        "angle": ys,
        "p25": lo,
        "p75": hi,
    }


def run_position(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Dict[str, List[float]]:
    birth = probe["tokens"] - probe["delta"]
    u0 = encode_rows(model, probe, birth, device, batch_size)
    probe_delta = equalized_probe_delta(probe["delta"], probe["lengths"])
    recency_out: List[int] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    for recency in RECENCIES:
        keep = probe["lengths"] > int(recency)
        if int(keep.sum()) < 16:
            print(f"  pos r={recency}: skip n={int(keep.sum())}", flush=True)
            continue
        idx = keep.nonzero(as_tuple=False).view(-1)
        sub = {
            "lengths": probe["lengths"][idx],
            "timestamps": probe["timestamps"][idx],
        }
        if "ids" in probe:
            sub["ids"] = probe["ids"][idx]
        hybrid = birth[idx].clone()
        pos = recency_index(sub["lengths"], recency)
        batch = torch.arange(int(idx.numel()))
        hybrid[batch, pos] = hybrid[batch, pos] + probe_delta[idx]
        users = encode_rows(model, sub, hybrid, device, batch_size)
        angles = angle_deg(users, u0[idx]).numpy()
        stats = summarize(angles)
        recency_out.append(int(recency))
        ys.append(stats["angle"])
        lo.append(stats["p25"])
        hi.append(stats["p75"])
        print(
            f"  pos r={recency} angle={stats['angle']:.3f} n={stats['n']}",
            flush=True,
        )
    return {"recency": recency_out, "angle": ys, "p25": lo, "p75": hi}


def run_position_ranges(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    mag: float,
) -> Dict[str, List[Any]]:
    """Same equalized Δ on every token in a recency band."""
    birth = probe["tokens"] - probe["delta"]
    u0 = encode_rows(model, probe, birth, device, batch_size)
    if float(mean_token_delta(probe["delta"], probe["lengths"]).mean()) > 1e-6:
        probe_delta = equalized_probe_delta(probe["delta"], probe["lengths"])
    else:
        probe_delta = synthetic_equalized_delta(birth, probe["lengths"], mag)
    width = int(birth.shape[1])
    lows: List[int] = []
    highs: List[int] = []
    labels: List[str] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    widths: List[float] = []
    max_len = int(probe["lengths"].max().item())
    for low, high in POSITION_RANGES:
        if int(low) >= max_len:
            print(f"  range [{low},{high}): skip beyond L={max_len}", flush=True)
            continue
        high = min(int(high), max_len)
        if high <= int(low):
            continue
        keep = probe["lengths"] >= int(high)
        if int(keep.sum()) < 8:
            keep = probe["lengths"] > int(low)
        if int(keep.sum()) < 8:
            print(f"  range [{low},{high}): skip n={int(keep.sum())}", flush=True)
            continue
        idx = keep.nonzero(as_tuple=False).view(-1)
        sub = {
            "lengths": probe["lengths"][idx],
            "timestamps": probe["timestamps"][idx],
        }
        if "ids" in probe:
            sub["ids"] = probe["ids"][idx]
        mask = recency_range_mask(sub["lengths"], width, low, high).to(birth.dtype)
        hybrid = birth[idx] + probe_delta[idx].unsqueeze(1) * mask.unsqueeze(-1)
        users = encode_rows(model, sub, hybrid, device, batch_size)
        angles = angle_deg(users, u0[idx]).numpy()
        stats = summarize(angles)
        n_tok = float(mask.sum(dim=1).float().mean())
        lows.append(int(low))
        highs.append(int(high))
        labels.append(range_label(low, high))
        ys.append(stats["angle"])
        lo.append(stats["p25"])
        hi.append(stats["p75"])
        widths.append(n_tok)
        print(
            f"  range [{low},{high}) ntok={n_tok:.1f} "
            f"angle={stats['angle']:.3f} n={stats['n']}",
            flush=True,
        )
    return {
        "low": lows,
        "high": highs,
        "label": labels,
        "width": widths,
        "angle": ys,
        "p25": lo,
        "p75": hi,
    }


def run_token_magnitude(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    recency: int = 0,
) -> Dict[str, List[float]]:
    """Scale one equalized Δ at a fixed recency. Isolated size effect."""
    birth = probe["tokens"] - probe["delta"]
    keep = probe["lengths"] > int(recency)
    idx = keep.nonzero(as_tuple=False).view(-1)
    sub = {
        "lengths": probe["lengths"][idx],
        "timestamps": probe["timestamps"][idx],
    }
    if "ids" in probe:
        sub["ids"] = probe["ids"][idx]
    birth = birth[idx]
    u0 = encode_rows(model, sub, birth, device, batch_size)
    base = equalized_probe_delta(probe["delta"], probe["lengths"])[idx]
    token_l2 = base.norm(dim=-1)
    pos = recency_index(sub["lengths"], recency)
    batch = torch.arange(int(idx.numel()))
    xs: List[float] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    for alpha in MAG_ALPHAS:
        hybrid = birth.clone()
        hybrid[batch, pos] = hybrid[batch, pos] + float(alpha) * base
        users = encode_rows(model, sub, hybrid, device, batch_size)
        angles = angle_deg(users, u0).numpy()
        stats = summarize(angles)
        xs.append(float((token_l2 * float(alpha)).mean()))
        ys.append(0.0 if alpha == 0.0 else stats["angle"])
        lo.append(0.0 if alpha == 0.0 else stats["p25"])
        hi.append(0.0 if alpha == 0.0 else stats["p75"])
        print(
            f"  token r={recency} α={alpha:.2f} ||Δ||={xs[-1]:.4f} "
            f"angle={ys[-1]:.3f} n={stats['n']}",
            flush=True,
        )
    return {
        "recency": int(recency),
        "alpha": [float(a) for a in MAG_ALPHAS],
        "delta": xs,
        "angle": ys,
        "p25": lo,
        "p75": hi,
    }


def profile_real_delta(probe: Mapping[str, torch.Tensor]) -> Dict[str, List[float]]:
    """Mean per-token ||Δ|| / sequence mean, grouped by recency."""
    delta = probe["delta"].float()
    lengths = probe["lengths"].long()
    l2 = delta.norm(dim=-1)
    positions = torch.arange(l2.shape[1]).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    mean = (l2 * valid.to(l2.dtype)).sum(dim=1) / lengths.float().clamp_min(1.0)
    recency_out: List[int] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    raw: List[float] = []
    batch = torch.arange(l2.shape[0])
    for recency in RECENCIES:
        keep = lengths > int(recency)
        if int(keep.sum()) < 16:
            continue
        idx = recency_index(lengths, recency)
        ratio = (l2[batch, idx] / mean.clamp_min(1e-8))[keep].numpy()
        stats = summarize(ratio)
        recency_out.append(int(recency))
        ys.append(stats["angle"])
        lo.append(stats["p25"])
        hi.append(stats["p75"])
        raw.append(float(l2[batch, idx][keep].mean()))
    return {
        "recency": recency_out,
        "ratio": ys,
        "p25": lo,
        "p75": hi,
        "delta": raw,
    }


def kuairec_append_birth_probe(
    spec: Mapping[str, Any],
    device: torch.device,
    template: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Re-train KuaiRec embeddings and record each eval token's birth at append time."""
    dataset = str(spec["dataset"])
    args = SimpleNamespace(
        dataset=dataset,
        seq_csv="",
        setup_json="",
        checkpoint="",
        output_dir="/tmp",
        dim=50,
        n_blocks=5,
        dropout=0.2,
        emb_lr=float(spec.get("emb_lr", 3e-4)),
        num_negatives=512,
        max_seq_len=0,
        recency_divisor=0.0,
        n_train_users=int(spec["n_train"]),
        n_eval_users=int(spec["n_eval"]),
        max_visits=int(spec["max_visits"]),
        prefill_len=int(spec["prefill_len"]),
        seed=20260815,
        device=str(device),
    )
    apply_dataset_defaults(args)
    item2id, num_items, setup_users, _meta = load_setup(args.setup_json)
    restrict = setup_users or None
    anchor, online = load_last_window(
        args.seq_csv,
        item2id,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        restrict_users=restrict,
    )
    n_need = args.n_train_users + args.n_eval_users
    ranked = None
    for visits in (args.max_visits, 64, 32, 16):
        prefill = min(int(args.prefill_len), 32 if visits < 32 else int(args.prefill_len))
        try:
            ranked = select_users(
                anchor,
                online,
                prefill_len=prefill,
                max_visits=int(visits),
                n_users=n_need,
            )
            args.max_visits = int(visits)
            args.prefill_len = int(prefill)
            break
        except RuntimeError as exc:
            print(f"  select_users visits={visits} failed: {exc}", flush=True)
    if ranked is None:
        raise RuntimeError("kuairec: not enough long sequences for append-birth")
    train_users, _eval_users = split_users(
        ranked,
        n_train=args.n_train_users,
        n_eval=args.n_eval_users,
        seed=args.seed,
        pinned=ranked[: min(8, args.n_eval_users)],
    )
    model, optimizer, loss_module, sampler = build_trainables(
        args, num_items, int(args.max_seq_len), device
    )
    table = model._embedding_module._item_emb.weight
    freeze_dense_train_embeddings(model)
    events: List[Tuple[int, int, int, List[Tuple[int, int]]]] = []
    for uid in train_users:
        hist = list(anchor[uid][-args.prefill_len :])
        for item_id, timestamp in online[uid][: args.max_visits]:
            events.append((int(timestamp), int(uid), int(item_id), list(hist)))
            hist.append((int(item_id), int(timestamp)))
    events.sort(key=lambda row: row[0])

    ids = template["ids"].long()
    timestamps = template["timestamps"].long()
    lengths = template["lengths"].long()
    births: List[Tuple[int, int, int, int]] = []
    for seq_i, length in enumerate(lengths.tolist()):
        for pos in range(int(length)):
            births.append(
                (int(timestamps[seq_i, pos].item()), seq_i, pos, int(ids[seq_i, pos].item()))
            )
    births.sort(key=lambda row: (row[0], row[1], row[2]))

    birth_emb = torch.zeros_like(template["tokens"])
    filled = torch.zeros(ids.shape[0], ids.shape[1], dtype=torch.bool)
    max_steps = len(events)
    steps = 0
    cursor = 0
    e0 = table.detach().float().cpu().clone()

    def flush_births(cutoff: int) -> None:
        nonlocal cursor
        while cursor < len(births) and births[cursor][0] <= cutoff:
            _ts, seq_i, pos, item = births[cursor]
            if 0 <= item < table.shape[0]:
                birth_emb[seq_i, pos] = table[item].detach().float().cpu()
                filled[seq_i, pos] = True
            cursor += 1

    print(
        f"kuairec append-birth train_users={len(train_users)} "
        f"eval_tokens={len(births)} events={len(events)}",
        flush=True,
    )
    for timestamp, uid, item_id, hist in events:
        if steps >= max_steps:
            break
        flush_births(int(timestamp))
        example = make_example(uid, item_id, hist, int(args.max_seq_len))
        if example is None:
            continue
        train_one_click(
            model, optimizer, loss_module, sampler, example, int(args.max_seq_len), device
        )
        steps += 1
        if steps % 200 == 0 or steps == max_steps:
            with torch.no_grad():
                mean_d = float((table.detach().float().cpu() - e0).norm(dim=-1).mean())
            print(f"  step {steps} table_mean||Δ||={mean_d:.4f} births={int(filled.sum())}", flush=True)
    flush_births(10**18)
    et = table.detach().float().cpu()
    valid = torch.arange(ids.shape[1]).view(1, -1) < lengths.view(-1, 1)
    missing = (~filled) & valid
    item_ids = ids.clamp(min=0, max=et.shape[0] - 1)
    if bool(missing.any()):
        birth_emb[missing] = et[item_ids[missing]]
        print(f"  filled leftover births n={int(missing.sum())}", flush=True)
    now = torch.zeros_like(birth_emb)
    now[valid] = et[item_ids[valid]]
    delta = now - birth_emb
    print(
        f"  append-birth mean||Δ||={float(mean_token_delta(delta, lengths).mean()):.4f} "
        f"last||Δ||={float(delta[torch.arange(delta.shape[0]), lengths-1].norm(dim=-1).mean()):.4f}",
        flush=True,
    )
    del model, optimizer, loss_module, sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pack_probe(now, delta, lengths, timestamps, ids=ids)


def last_k_mask(lengths: torch.Tensor, width: int, k: int) -> torch.Tensor:
    positions = torch.arange(width).view(1, -1)
    recency = lengths.view(-1, 1) - 1 - positions
    valid = positions < lengths.view(-1, 1)
    return valid & (recency >= 0) & (recency < int(k))


def run_last_k(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Dict[str, List[float]]:
    birth = probe["tokens"] - probe["delta"]
    u0 = encode_rows(model, probe, birth, device, batch_size)
    u_full = encode_rows(model, probe, probe["tokens"], device, batch_size)
    full = angle_deg(u_full, u0).clamp_min(1e-4)
    width = int(birth.shape[1])
    ks: List[int] = []
    ys: List[float] = []
    lo: List[float] = []
    hi: List[float] = []
    angles: List[float] = []
    for k in LAST_KS:
        mask = last_k_mask(probe["lengths"], width, k).unsqueeze(-1).to(birth.dtype)
        hybrid = birth + probe["delta"] * mask
        users = encode_rows(model, probe, hybrid, device, batch_size)
        ang = angle_deg(users, u0)
        frac = (ang / full).numpy()
        stats = summarize(frac)
        ks.append(int(k))
        ys.append(stats["angle"])
        lo.append(stats["p25"])
        hi.append(stats["p75"])
        angles.append(float(ang.mean()))
        print(
            f"  last-{k} frac={stats['angle']:.3f} angle={angles[-1]:.3f} n={stats['n']}",
            flush=True,
        )
    return {
        "k": ks,
        "fraction": ys,
        "p25": lo,
        "p75": hi,
        "angle": angles,
    }


def load_long_user_windows(
    seq_csv: str,
    item2id: Mapping[int, int],
    *,
    window: int,
    n_sample: int,
    seed: int,
    pool: int = LONG_POOL,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    print(
        f"loading length>={window} windows from {seq_csv} "
        f"(want {n_sample}, pool {pool})",
        flush=True,
    )
    rows: List[List[Tuple[int, int]]] = []
    n_seen = 0
    n_long = 0
    with open(seq_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            n_seen += 1
            ids = _parse_int_list(row["sequence_item_ids"])
            timestamps = _parse_int_list(row["sequence_timestamps"])
            pairs = [
                (item2id[int(item_id)], int(timestamp))
                for item_id, timestamp in zip(ids, timestamps)
                if int(item_id) in item2id
            ]
            if len(pairs) < int(window):
                continue
            n_long += 1
            rows.append(pairs[-int(window) :])
            if len(rows) >= int(pool):
                break
    if len(rows) < 8:
        raise RuntimeError(
            f"{seq_csv}: only {len(rows)} users with mapped length>={window} "
            f"(scanned {n_seen}, long={n_long})"
        )
    g = torch.Generator().manual_seed(int(seed))
    if len(rows) > int(n_sample):
        perm = torch.randperm(len(rows), generator=g)[: int(n_sample)]
        rows = [rows[int(i)] for i in perm.tolist()]
    ids = torch.tensor(
        [[item for item, _ts in window_row] for window_row in rows], dtype=torch.long
    )
    timestamps = torch.tensor(
        [[ts for _item, ts in window_row] for window_row in rows], dtype=torch.long
    )
    lengths = torch.full((len(rows),), int(window), dtype=torch.long)
    print(
        f"  scanned={n_seen} long={n_long} kept={int(ids.shape[0])} "
        f"width={int(ids.shape[1])}",
        flush=True,
    )
    return ids, timestamps, lengths


def target_window(_spec: Mapping[str, Any]) -> int:
    return int(LONG_WINDOW)


def probe_from_long_csv(
    spec: Mapping[str, Any],
    args: argparse.Namespace,
    model,
    item2id: Mapping[int, int],
    device: torch.device,
    window: int,
) -> Dict[str, torch.Tensor]:
    dataset = str(spec["dataset"])
    seq_csv = DATASETS[dataset]["seq_csv"]
    n_sample = min(int(getattr(args, "n_long", 64)), int(args.n_sample))
    ids, timestamps, lengths = load_long_user_windows(
        seq_csv,
        item2id,
        window=int(window),
        n_sample=n_sample,
        seed=args.seed,
    )
    table = model._embedding_module._item_emb.weight.detach().float().cpu()
    safe = ids.clamp(min=0, max=table.shape[0] - 1)
    tokens = table[safe]
    delta = torch.zeros_like(tokens)
    print(
        f"  long probe n={int(tokens.shape[0])} width={int(tokens.shape[1])} "
        f"table={tuple(table.shape)}",
        flush=True,
    )
    return pack_probe(tokens, delta, lengths, timestamps, ids=ids)


def collect_long_probe(
    spec: Mapping[str, Any],
    args: argparse.Namespace,
    model,
    item2id: Mapping[int, int],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    window = target_window(spec)
    path = os.path.join(FIGURE_DIR, "probes", f"{spec['key']}_long{window}.pt")
    if args.reuse_probe and os.path.isfile(path):
        return load_probe(path)
    probe = probe_from_long_csv(spec, args, model, item2id, device, window)
    save_probe(path, probe)
    return probe


def collect_probe(spec: Mapping[str, Any], args: argparse.Namespace) -> Dict[str, torch.Tensor]:
    probe_path = os.path.join(FIGURE_DIR, "probes", f"{spec['key']}.pt")
    if args.reuse_probe and os.path.isfile(probe_path):
        return load_probe(probe_path)
    if spec["source"] == "walk_cache":
        probe = probe_from_walk_cache(
            repo_path(spec["walk_cache"]), args.n_sample, args.seed
        )
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        probe = probe_from_emb_only(spec, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    save_probe(probe_path, probe)
    return probe


def serving_probe(
    spec: Mapping[str, Any],
    probe: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    if spec["key"] != "kuairec":
        return dict(probe)
    cached = os.path.join(FIGURE_DIR, "probes", "kuairec_append_birth.pt")
    if args.reuse_probe and os.path.isfile(cached):
        return load_probe(cached)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    walk_probe = kuairec_append_birth_probe(spec, device, probe)
    save_probe(cached, walk_probe)
    return walk_probe


def _angle_pack(angles: torch.Tensor, full: torch.Tensor) -> Dict[str, float]:
    stats = summarize(angles.numpy())
    frac = summarize((angles / full.clamp_min(1e-4)).numpy())
    return {
        "angle": stats["angle"],
        "p25": stats["p25"],
        "p75": stats["p75"],
        "fraction": frac["angle"],
        "frac_p25": frac["p25"],
        "frac_p75": frac["p75"],
    }


def run_aggregators(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Dict[str, Any]:
    """Last-token Δ vs broadcast sequence-mean Δ vs full per-token Δ."""
    birth = probe["tokens"] - probe["delta"]
    delta = probe["delta"]
    lengths = probe["lengths"]
    width = int(birth.shape[1])
    valid = (torch.arange(width).view(1, -1) < lengths.view(-1, 1)).to(birth.dtype)
    mean_vec = (delta * valid.unsqueeze(-1)).sum(dim=1) / lengths.float().clamp_min(
        1.0
    ).unsqueeze(-1)
    u0 = encode_rows(model, probe, birth, device, batch_size)
    u_full = encode_rows(model, probe, probe["tokens"], device, batch_size)
    full = angle_deg(u_full, u0)
    mask1 = last_k_mask(lengths, width, 1).to(birth.dtype)
    u_last = encode_rows(
        model, probe, birth + delta * mask1.unsqueeze(-1), device, batch_size
    )
    u_mean = encode_rows(
        model,
        probe,
        birth + mean_vec.unsqueeze(1) * valid.unsqueeze(-1),
        device,
        batch_size,
    )
    out = {
        "last": _angle_pack(angle_deg(u_last, u0), full),
        "mean": _angle_pack(angle_deg(u_mean, u0), full),
        "full": _angle_pack(full, full),
        "mean_l2": float(mean_vec.norm(dim=-1).mean()),
        "last_l2": float(
            delta[torch.arange(delta.shape[0]), lengths - 1].norm(dim=-1).mean()
        ),
    }
    print(
        f"  last={out['last']['angle']:.3f}° ({100 * out['last']['fraction']:.1f}%)  "
        f"mean={out['mean']['angle']:.3f}° ({100 * out['mean']['fraction']:.1f}%)  "
        f"full={out['full']['angle']:.3f}°  "
        f"||meanΔ||={out['mean_l2']:.4f} ||Δ_last||={out['last_l2']:.4f}",
        flush=True,
    )
    return out


def run_new_old_split(
    model,
    probe: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    k: int = 1,
) -> Dict[str, Any]:
    birth = probe["tokens"] - probe["delta"]
    delta = probe["delta"]
    lengths = probe["lengths"]
    width = int(birth.shape[1])
    u0 = encode_rows(model, probe, birth, device, batch_size)
    u_full = encode_rows(model, probe, probe["tokens"], device, batch_size)
    full = angle_deg(u_full, u0)
    mask = last_k_mask(lengths, width, k).unsqueeze(-1).to(birth.dtype)
    ang_new = angle_deg(encode_rows(model, probe, birth + delta * mask, device, batch_size), u0)
    ang_old = angle_deg(
        encode_rows(model, probe, birth + delta * (1.0 - mask), device, batch_size), u0
    )

    def pack(angles: torch.Tensor) -> Dict[str, float]:
        stats = summarize(angles.numpy())
        frac = summarize((angles / full.clamp_min(1e-4)).numpy())
        return {
            "angle": stats["angle"],
            "p25": stats["p25"],
            "p75": stats["p75"],
            "fraction": frac["angle"],
            "frac_p25": frac["p25"],
            "frac_p75": frac["p75"],
        }

    out = {
        "k": int(k),
        "full": pack(full),
        "new": pack(ang_new),
        "old": pack(ang_old),
    }
    print(
        f"  split last-{k} new={out['new']['angle']:.3f}° "
        f"({100 * out['new']['fraction']:.1f}%)  "
        f"old={out['old']['angle']:.3f}° "
        f"({100 * out['old']['fraction']:.1f}%)  "
        f"full={out['full']['angle']:.3f}°",
        flush=True,
    )
    return out


def run_real_delta(
    spec: Mapping[str, Any],
    probe: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, List[float]]:
    if spec["key"] != "kuairec":
        return profile_real_delta(probe)
    cached = os.path.join(FIGURE_DIR, "probes", "kuairec_append_birth.pt")
    if args.reuse_probe and os.path.isfile(cached):
        return profile_real_delta(load_probe(cached))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== {spec['key']} append-time Δ on {device} ===", flush=True)
    walk_probe = kuairec_append_birth_probe(spec, device, probe)
    save_probe(cached, walk_probe)
    return profile_real_delta(walk_probe)


def run_dataset(
    spec: Mapping[str, Any],
    probe: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    real_delta = None
    split = None
    if args.only_position_ranges:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        print(f"=== {spec['key']} position ranges on {device} ===", flush=True)
        model, _cfg, item2id, _num_items = load_frozen_model(spec["dataset"], device)
        long_probe = collect_long_probe(spec, args, model, item2id, device)
        mag = float(getattr(args, "delta_mag", 0.10))
        expand_model_to_history(model, int(long_probe["tokens"].size(1)), device)
        with torch.inference_mode():
            position_ranges = run_position_ranges(
                model, long_probe, device, args.batch_size, mag
            )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "key": spec["key"],
            "label": spec["label"],
            "n": int(long_probe["lengths"].shape[0]),
            "mean_length": float(long_probe["lengths"].float().mean()),
            "mean_delta": mag,
            "full_drift_angle": None,
            "magnitude": None,
            "position": None,
            "lastk": None,
            "token_mag": None,
            "real_delta": None,
            "split": None,
            "aggregators": None,
            "position_ranges": position_ranges,
        }
    if args.only_real_delta:
        real_delta = run_real_delta(spec, probe, args)
        return {
            "key": spec["key"],
            "label": spec["label"],
            "n": int(probe["lengths"].shape[0]),
            "mean_length": float(probe["lengths"].float().mean()),
            "mean_delta": float(mean_token_delta(probe["delta"], probe["lengths"]).mean()),
            "full_drift_angle": None,
            "magnitude": None,
            "position": None,
            "lastk": None,
            "token_mag": None,
            "real_delta": real_delta,
            "split": None,
        }
    if args.only_lastk_real:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        serve = serving_probe(spec, probe, args)
        print(f"=== {spec['key']} last-k real Δ on {device} ===", flush=True)
        model, _cfg, _item2id, _num_items = load_frozen_model(spec["dataset"], device)
        with torch.inference_mode():
            lastk_real = run_last_k(model, serve, device, args.batch_size)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "key": spec["key"],
            "label": spec["label"],
            "n": int(serve["lengths"].shape[0]),
            "mean_length": float(serve["lengths"].float().mean()),
            "mean_delta": float(mean_token_delta(serve["delta"], serve["lengths"]).mean()),
            "full_drift_angle": None,
            "magnitude": None,
            "position": None,
            "lastk": None,
            "lastk_real": lastk_real,
            "token_mag": None,
            "real_delta": None,
            "split": None,
        }
    if args.only_aggregators:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        serve = serving_probe(spec, probe, args)
        print(f"=== {spec['key']} aggregators on {device} ===", flush=True)
        model, _cfg, _item2id, _num_items = load_frozen_model(spec["dataset"], device)
        with torch.inference_mode():
            aggregators = run_aggregators(model, serve, device, args.batch_size)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "key": spec["key"],
            "label": spec["label"],
            "n": int(serve["lengths"].shape[0]),
            "mean_length": float(serve["lengths"].float().mean()),
            "mean_delta": float(mean_token_delta(serve["delta"], serve["lengths"]).mean()),
            "full_drift_angle": aggregators["full"]["angle"],
            "magnitude": None,
            "position": None,
            "lastk": None,
            "lastk_real": None,
            "token_mag": None,
            "real_delta": None,
            "split": None,
            "aggregators": aggregators,
        }
    if args.only_split:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        serve = serving_probe(spec, probe, args)
        print(f"=== {spec['key']} new/old split on {device} ===", flush=True)
        model, _cfg, _item2id, _num_items = load_frozen_model(spec["dataset"], device)
        with torch.inference_mode():
            split = run_new_old_split(model, serve, device, args.batch_size, k=1)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "key": spec["key"],
            "label": spec["label"],
            "n": int(serve["lengths"].shape[0]),
            "mean_length": float(serve["lengths"].float().mean()),
            "mean_delta": float(mean_token_delta(serve["delta"], serve["lengths"]).mean()),
            "full_drift_angle": split["full"]["angle"],
            "magnitude": None,
            "position": None,
            "lastk": None,
            "token_mag": None,
            "real_delta": None,
            "split": split,
        }
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== {spec['key']} encode on {device} ===", flush=True)
    model, _cfg, _item2id, _num_items = load_frozen_model(spec["dataset"], device)
    with torch.inference_mode():
        birth = probe["tokens"] - probe["delta"]
        u_birth = encode_rows(model, probe, birth, device, args.batch_size)
        u_now = encode_rows(model, probe, probe["tokens"], device, args.batch_size)
        full_angle = float(angle_deg(u_now, u_birth).mean())
        print(f"  sanity encode(e_now) vs encode(e_birth)={full_angle:.3f} deg", flush=True)
        skip = bool(args.only_lastk or args.only_token_mag)
        magnitude = None if skip else run_magnitude(
            model, probe, device, args.batch_size
        )
        position = None if skip else run_position(
            model, probe, device, args.batch_size
        )
        lastk = None if args.only_token_mag else run_last_k(
            model, probe, device, args.batch_size
        )
        token_mag = None if args.only_lastk else run_token_magnitude(
            model, probe, device, args.batch_size, recency=0
        )
        real_delta = run_real_delta(spec, probe, args)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "key": spec["key"],
        "label": spec["label"],
        "n": int(probe["lengths"].shape[0]),
        "mean_length": float(probe["lengths"].float().mean()),
        "mean_delta": float(mean_token_delta(probe["delta"], probe["lengths"]).mean()),
        "full_drift_angle": full_angle,
        "magnitude": magnitude,
        "position": position,
        "lastk": lastk,
        "token_mag": token_mag,
        "real_delta": real_delta,
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260903)
    result.add_argument("--batch-size", type=int, default=16)
    result.add_argument("--n-sample", type=int, default=256)
    result.add_argument("--n-long", type=int, default=64)
    result.add_argument("--delta-mag", type=float, default=0.10)
    result.add_argument("--reuse-probe", action="store_true", default=True)
    result.add_argument("--rebuild-probe", action="store_true")
    result.add_argument(
        "--datasets",
        default="kuairec,kuairand,recflow",
        help="comma-separated paper keys",
    )
    result.add_argument(
        "--only-lastk",
        action="store_true",
        help="reuse data.json magnitude/position; only encode last-k real Δ",
    )
    result.add_argument(
        "--only-token-mag",
        action="store_true",
        help="reuse data.json; only encode one-token magnitude sweep",
    )
    result.add_argument(
        "--only-real-delta",
        action="store_true",
        help="reuse probes/data.json; only profile serving-time ||Δ|| vs recency",
    )
    result.add_argument(
        "--only-split",
        action="store_true",
        help="reuse probes/data.json; only encode last-token vs older-history real Δ",
    )
    result.add_argument(
        "--only-lastk-real",
        action="store_true",
        help="reuse probes/data.json; last-k real-Δ recovery on serving-time births",
    )
    result.add_argument(
        "--only-aggregators",
        action="store_true",
        help="reuse probes/data.json; last vs mean vs full real-Δ rotation",
    )
    result.add_argument(
        "--only-position-ranges",
        action="store_true",
        help="encode equalized Δ on recency ranges of length-1024 sequences",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if args.rebuild_probe:
        args.reuse_probe = False
    os.makedirs(os.path.join(FIGURE_DIR, "probes"), exist_ok=True)
    wanted = {name.strip() for name in args.datasets.split(",") if name.strip()}
    existing: Dict[str, Dict[str, Any]] = {}
    out = os.path.join(FIGURE_DIR, "data.json")
    if os.path.isfile(out):
        with open(out) as handle:
            for item in json.load(handle)["series"]:
                existing[item["key"]] = item
    by_key: Dict[str, Dict[str, Any]] = dict(existing)
    for spec in PAPER_DATASETS:
        if spec["key"] not in wanted:
            continue
        probe = collect_probe(spec, args)
        item = run_dataset(spec, probe, args)
        prev = existing.get(spec["key"], {})
        for field in (
            "magnitude",
            "position",
            "lastk",
            "lastk_real",
            "token_mag",
            "real_delta",
            "split",
            "aggregators",
            "position_ranges",
            "full_drift_angle",
        ):
            if item.get(field) is None:
                item[field] = prev.get(field)
        by_key[spec["key"]] = item
    series = [
        by_key[spec["key"]]
        for spec in PAPER_DATASETS
        if spec["key"] in by_key
    ]
    if not series:
        raise RuntimeError("no datasets ran")
    payload = {"series": series}
    out = os.path.join(FIGURE_DIR, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out, flush=True)


if __name__ == "__main__":
    main()
