#!/usr/bin/env python3
"""
True KV-cache accumulation under recurring visits.

Uses research HSTU encode(..., return_cache_states / delta_x_offsets):
  - visit 0: prefill with e_0, store real per-layer (v, q, k, out) cache
  - emb table updates e_0 -> e_1 -> ... between visits
  - later visits: KEEP old cache K/V; append each new token with CURRENT emb
    via one-token delta updates (API supports 1 new position / sequence / step)

This is NOT the multi-version-embedding equivalence trick.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import fbgemm_gpu  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_vpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_user_visit_motivation.py")
_spec = importlib.util.spec_from_file_location("kuai_visit", _vpath)
assert _spec and _spec.loader
_v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v)

build_hstu = _v.build_hstu
encode_with_emb = _v.encode_with_emb
load_hot_user_sequences = _v.load_hot_user_sequences
batch_from_visits = _v.batch_from_visits
freeze_non_embedding = _v.freeze_non_embedding
set_seed = _v.set_seed
normalize_t = _v.normalize_t
collate_batch = _v.collate_batch
pad_for_hstu = _v.pad_for_hstu


def load_hot_user_sequences_aligned_ckpt(
    log_paths: Sequence[str],
    n_probe: int,
    n_train_users: int,
    max_seq_len: int,
    visit_len: int,
    min_visits: int,
    min_item_freq: int,
    max_items: int,
    vocab_max_users: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    Rebuild item2id exactly like train_kuairand_hstu_b5_full (top vocab_max_users,
    most_common(max_items) with min_item_freq), then build visit prefixes.
    """
    frames = []
    for p in log_paths:
        print(f"loading {p}", flush=True)
        df = pd.read_csv(p, usecols=["user_id", "video_id", "time_ms", "is_click"])
        df = df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["user_id", "time_ms"])
    counts = df.groupby("user_id").size().sort_values(ascending=False)
    vocab_users = counts.head(vocab_max_users).index.tolist()
    df_vocab = df[df.user_id.isin(vocab_users)].copy()
    item_freq = Counter(df_vocab.video_id.tolist())
    keep = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep)}
    print(
        f"aligned vocab: users={len(vocab_users)} kept_items={len(item2id)} "
        f"(min_freq={min_item_freq}, max_items={max_items})",
        flush=True,
    )

    min_clicks = visit_len * min_visits + 5
    eligible = counts[counts >= min_clicks].index.tolist()
    hot = eligible[: max(n_probe + n_train_users, n_probe)]
    probe_uids = hot[:n_probe]
    train_pool = hot[: n_probe + n_train_users]

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    df_pool = df[df.user_id.isin(train_pool)]
    for uid, vid, ts in df_pool[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    visits_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for uid in train_pool:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < visit_len * min_visits:
            continue
        vs = []
        for v in range(min_visits):
            end = (v + 1) * visit_len
            chunk = pairs[:end][-max_seq_len:]
            ids = [x[0] for x in chunk]
            tss = [x[1] for x in chunk]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": ids,
                    "history_ts": tss,
                    "target": ids[-1],
                    "n_clicks_seen": end,
                }
            )
        visits_by_user[int(uid)] = vs

    probe_uids = [u for u in probe_uids if u in visits_by_user][:n_probe]
    train_examples: List[Dict[str, Any]] = []
    for uid, vs in visits_by_user.items():
        pairs = seqs[uid]
        ids = [x[0] for x in pairs]
        tss = [x[1] for x in pairs]
        stride = max(1, len(ids) // 40)
        for t in range(4, min(len(ids), max_seq_len + 200), stride):
            hist = ids[:t][-max_seq_len:]
            ts_hist = tss[:t][-max_seq_len:]
            train_examples.append(
                {
                    "user_id": uid,
                    "history": hist[:-1],
                    "history_ts": ts_hist[:-1],
                    "target": hist[-1],
                }
            )

    tracked = [u for u in train_pool if u in visits_by_user]
    meta = {
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "tracked_user_ids": tracked,
        "n_tracked": len(tracked),
        "probe_click_counts": {str(u): int(counts[u]) for u in probe_uids},
        "num_items": len(item2id),
        "visit_len": visit_len,
        "min_visits": min_visits,
        "n_train_examples": len(train_examples),
        "vocab_aligned": True,
        "vocab_max_users": vocab_max_users,
    }
    print(
        json.dumps(
            {k: v for k, v in meta.items() if k != "tracked_user_ids"}, indent=2
        ),
        flush=True,
    )
    return meta, train_examples, {u: visits_by_user[u] for u in tracked}


def _safe_load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    """Read-only load; never writes back to ckpt_path."""
    abs_ckpt = os.path.abspath(ckpt_path)
    if not os.path.isfile(abs_ckpt):
        raise FileNotFoundError(abs_ckpt)
    state = torch.load(abs_ckpt, map_location=device, weights_only=False)
    sd = state.get("model_state_dict", state)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(
        f"loaded checkpoint (read-only) {abs_ckpt} "
        f"epoch={state.get('epoch')} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )

# HSTUCacheState = (v_jagged, padded_q, padded_k, out_jagged)
CacheLayers = List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]


def _clone_cache(cache: CacheLayers) -> CacheLayers:
    out: CacheLayers = []
    for v, pq, pk, o in cache:
        out.append((v.clone(), pq.clone(), pk.clone(), o.clone()))
    return out


def _expand_cache_one_token(
    cache: CacheLayers, old_lengths: torch.Tensor
) -> Tuple[CacheLayers, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Grow jagged v/out by +1 slot per batch row (for one new token).
    Returns expanded cache, new_lengths, new_offsets, jagged_idx of new token.
    """
    device = old_lengths.device
    B = int(old_lengths.numel())
    new_lengths = old_lengths + 1
    old_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(old_lengths)
    new_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
    jagged_new_idx = new_offsets[1:] - 1  # [B]

    expanded: CacheLayers = []
    for v, pq, pk, o in cache:
        nv = torch.zeros(
            int(new_offsets[-1].item()),
            v.shape[-1],
            device=device,
            dtype=v.dtype,
        )
        no = torch.zeros(
            int(new_offsets[-1].item()),
            o.shape[-1],
            device=device,
            dtype=o.dtype,
        )
        for b in range(B):
            o0, o1 = int(old_offsets[b].item()), int(old_offsets[b + 1].item())
            n0 = int(new_offsets[b].item())
            L = o1 - o0
            if L > 0:
                nv[n0 : n0 + L] = v[o0:o1]
                no[n0 : n0 + L] = o[o0:o1]
        expanded.append((nv, pq.clone(), pk.clone(), no))
    return expanded, new_lengths, new_offsets, jagged_new_idx


@torch.no_grad()
def encode_prefill_cache(
    model,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_ts: torch.Tensor,
    emb_table: torch.Tensor,
    max_output_length: int = 11,
) -> Tuple[torch.Tensor, CacheLayers]:
    """Full encode with emb_table; return u and real KV cache states."""
    model.eval()
    past_ids, past_ts, past_lengths = pad_for_hstu(
        past_ids, past_ts, past_lengths, max_output_length
    )
    past_emb = emb_table.to(past_ids.device)[past_ids]
    u, cache = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_emb,
        past_payloads={"timestamps": past_ts},
        return_cache_states=True,
    )
    assert isinstance(cache, list)
    return normalize_t(u.float()), _clone_cache(cache)


@torch.no_grad()
def encode_append_tokens_true_kv(
    model,
    cache: CacheLayers,
    cur_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_ts: torch.Tensor,
    emb_table: torch.Tensor,
    start_len: int,
    end_len: int,
    max_output_length: int = 11,
) -> Tuple[torch.Tensor, CacheLayers, torch.Tensor]:
    """
    Append tokens [start_len, end_len) one-by-one with CURRENT emb_table,
    reusing cached K/V for positions < start_len (and previously appended).
    """
    model.eval()
    device = past_ids.device
    lengths = cur_lengths.clone()
    assert int(lengths.min().item()) == start_len
    assert int(lengths.max().item()) == start_len

    for pos in range(start_len, end_len):
        cache, lengths, _, jagged_idx = _expand_cache_one_token(cache, lengths)
        # full-width ids/ts; jagged only consumes first `lengths` cols.
        # Old positions' emb are ignored by delta path (cached K/V kept).
        ids_pad, ts_pad, lens_pad = pad_for_hstu(
            past_ids, past_ts, lengths, max_output_length
        )
        past_emb = emb_table.to(device)[ids_pad]
        delta = (
            jagged_idx.to(dtype=torch.int64),
            torch.full((lengths.numel(),), pos, dtype=torch.int64, device=device),
        )
        u, cache = model.encode(
            past_lengths=lens_pad,
            past_ids=ids_pad,
            past_embeddings=past_emb,
            past_payloads={"timestamps": ts_pad},
            delta_x_offsets=delta,
            cache=cache,
            return_cache_states=True,
        )
        assert isinstance(cache, list)
        cache = _clone_cache(cache)

    assert u is not None
    return normalize_t(u.float()), cache, lengths


@torch.no_grad()
def encode_chunked_single_emb(model, ids, lens, ts, emb, bs: int = 64):
    outs = []
    for s in range(0, ids.shape[0], bs):
        sl = slice(s, s + bs)
        outs.append(encode_with_emb(model, ids[sl], lens[sl], ts[sl], emb).cpu())
    return torch.cat(outs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--log-paths",
        nargs="+",
        default=[
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv",
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv",
        ],
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_kv_cache_visit_accum_d50",
    )
    p.add_argument(
        "--checkpoint",
        default="",
        help="Read-only HSTU checkpoint (never overwritten). Aligns vocab/arch.",
    )
    p.add_argument(
        "--vocab-max-users",
        type=int,
        default=1000,
        help="Users used to build item2id (must match train_kuairand_hstu_b5_full).",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--n-train-users", type=int, default=200)
    # no left-truncation: keep full history so true KV append is well-defined
    p.add_argument("--max-seq-len", type=int, default=320)
    p.add_argument("--visit-len", type=int, default=40)
    p.add_argument("--min-visits", type=int, default=8)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-items", type=int, default=40000)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--emb-lr", type=float, default=3e-3)
    p.add_argument("--gap", type=int, default=400)
    args = p.parse_args()

    assert args.max_seq_len >= args.visit_len * args.min_visits, (
        "max_seq_len must cover all visits (no truncation) for true KV append"
    )

    out_abs = os.path.abspath(args.output_dir)
    if args.checkpoint:
        ckpt_abs = os.path.abspath(args.checkpoint)
        ckpt_dir = os.path.dirname(ckpt_abs)
        if out_abs == ckpt_dir or out_abs.startswith(ckpt_dir + os.sep):
            raise SystemExit(
                f"refuse to write under checkpoint dir {ckpt_dir}; "
                f"choose a different --output-dir"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        meta, train_examples, visits_by_user = load_hot_user_sequences_aligned_ckpt(
            args.log_paths,
            args.n_probe,
            args.n_train_users,
            args.max_seq_len,
            args.visit_len,
            args.min_visits,
            args.min_item_freq,
            args.max_items,
            args.vocab_max_users,
        )
    else:
        meta, train_examples, visits_by_user = load_hot_user_sequences(
            args.log_paths,
            args.n_probe,
            args.n_train_users,
            args.max_seq_len,
            args.visit_len,
            args.min_visits,
            args.min_item_freq,
            args.max_items,
        )
    test_uids = [u for u in meta["probe_user_ids"] if u in visits_by_user]
    print(
        f"TRUE-KV accum dim={args.dim} blocks={args.n_blocks} "
        f"test={len(test_uids)} gap={args.gap} max_seq={args.max_seq_len} "
        f"ckpt={args.checkpoint or 'none'}",
        flush=True,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(
            {
                "args": vars(args),
                "protocol": (
                    "true KV: HSTU return_cache_states prefill; between visits emb "
                    "updates; append new tokens via delta_x_offsets keeping old K/V"
                ),
                "n_test": len(test_uids),
                "checkpoint_readonly": bool(args.checkpoint),
            },
            f,
            indent=2,
        )

    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    if args.checkpoint:
        _safe_load_checkpoint(model, args.checkpoint, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=64, softmax_temperature=0.05, model=model
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=meta["num_items"],
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, meta["num_items"] + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    rng = np.random.default_rng(args.seed)

    def run_train(n_steps: int, phase: str, emb_only: bool) -> None:
        nonlocal opt
        if emb_only:
            freeze_non_embedding(model)
            opt = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=args.emb_lr
            )
        for step in range(1, n_steps + 1):
            idx = rng.choice(len(train_examples), size=args.batch_size, replace=False)
            batch = collate_batch(
                [train_examples[i] for i in idx], args.max_seq_len, device
            )
            past_ids = batch["past_ids"].clone()
            past_ts = batch["past_ts"].clone()
            lengths = batch["lengths"]
            B, N = past_ids.shape
            scatter_index = lengths.clamp(max=N - 1)
            past_ids.scatter_(1, scatter_index.view(-1, 1), batch["targets"].view(-1, 1))
            last_ts = past_ts.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
            past_ts.scatter_(1, scatter_index.view(-1, 1), last_ts + 1)
            lengths_sup = (lengths + 1).clamp(max=N)
            model.eval()
            opt.zero_grad(set_to_none=True)
            input_emb = model.get_item_embeddings(past_ids)
            seq_emb = model(
                past_lengths=lengths_sup,
                past_ids=past_ids,
                past_embeddings=input_emb,
                past_payloads={"timestamps": past_ts},
            )
            negatives._item_emb = model._embedding_module._item_emb
            ar_mask = past_ids[:, 1:] != 0
            loss, _ = ar_loss(
                lengths=lengths_sup,
                output_embeddings=seq_emb[:, :-1, :],
                supervision_ids=past_ids[:, 1:],
                supervision_embeddings=input_emb[:, 1:, :],
                supervision_weights=ar_mask.float(),
                negatives_sampler=negatives,
                timestamps=past_ts,
            )
            loss.backward()
            opt.step()
            if step == 1 or step == n_steps or step % 100 == 0:
                print(
                    f"  [{phase}] {step}/{n_steps} loss={float(loss.detach()):.4f}",
                    flush=True,
                )

    print("warmup...", flush=True)
    run_train(args.warmup_steps, "warmup", emb_only=False)
    freeze_non_embedding(model)

    emb_snaps: List[torch.Tensor] = [
        model._embedding_module._item_emb.weight.detach().cpu().clone()
    ]

    # ---- visit 0 prefill with true KV cache ----
    v0 = [visits_by_user[u][0] for u in test_uids]
    ids, lens, ts = batch_from_visits(v0, args.max_seq_len, device)
    print(
        f"prefill visit0 L={int(lens[0])} with e_0 (true KV cache)...",
        flush=True,
    )
    u_kv, cache = encode_prefill_cache(model, ids, lens, ts, emb_snaps[0])
    u_oracle0 = encode_with_emb(model, ids, lens, ts, emb_snaps[0])
    cos0 = float((u_kv * u_oracle0).sum(-1).mean())
    print(f"  prefill vs oracle cos={cos0:.6f} (expect ~1)", flush=True)
    cur_lengths = lens.clone()

    curves: Dict[str, List[float]] = {
        "oracle": [1.0],
        "true_kv_accum": [1.0],
        "one_step_stale": [1.0],
        "e0_locked": [1.0],
    }
    du_curves: Dict[str, List[float]] = {
        "true_kv_accum": [0.0],
        "one_step_stale": [0.0],
        "e0_locked": [0.0],
    }
    per_visit: List[Dict[str, Any]] = []

    for v in range(1, args.min_visits):
        print(f"--- emb gap {args.gap} → e_{v} (emb updates, KV cache kept) ---", flush=True)
        run_train(args.gap, f"emb_v{v}", emb_only=True)
        emb_now = model._embedding_module._item_emb.weight.detach().cpu().clone()
        emb_snaps.append(emb_now)

        visits_now = [visits_by_user[u][v] for u in test_uids]
        ids, lens, ts = batch_from_visits(visits_now, args.max_seq_len, device)
        start_len = int(cur_lengths[0].item())
        end_len = int(lens[0].item())
        assert torch.all(lens == end_len)
        assert torch.all(cur_lengths == start_len)
        assert end_len == start_len + args.visit_len

        print(
            f"  true-KV append tokens [{start_len}, {end_len}) with e_{v}...",
            flush=True,
        )
        u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
            model,
            cache,
            cur_lengths,
            ids,
            ts,
            emb_snaps[v],
            start_len=start_len,
            end_len=end_len,
        )
        u_kv = u_kv.cpu()

        u_oracle = encode_chunked_single_emb(
            model, ids, lens, ts, emb_snaps[v]
        )
        u_step = encode_chunked_single_emb(
            model, ids, lens, ts, emb_snaps[v - 1]
        )
        u_e0 = encode_chunked_single_emb(model, ids, lens, ts, emb_snaps[0])

        def _cos(a, b):
            return float((normalize_t(a) * normalize_t(b)).sum(-1).mean())

        def _du(a, b):
            return float((a - b).norm(dim=-1).mean())

        cos_kv = _cos(u_kv, u_oracle)
        cos_step = _cos(u_step, u_oracle)
        cos_e0 = _cos(u_e0, u_oracle)
        row = {
            "visit": v,
            "cosine_true_kv_accum": cos_kv,
            "cosine_one_step_stale": cos_step,
            "cosine_e0_locked": cos_e0,
            "du_true_kv_accum": _du(u_kv, u_oracle),
            "du_one_step_stale": _du(u_step, u_oracle),
            "du_e0_locked": _du(u_e0, u_oracle),
            "mean_item_delta_vs_prev": float(
                (emb_snaps[v] - emb_snaps[v - 1]).norm(dim=-1).mean()
            ),
            "cached_prefix_len": start_len,
            "appended": end_len - start_len,
        }
        per_visit.append(row)
        curves["oracle"].append(1.0)
        curves["true_kv_accum"].append(cos_kv)
        curves["one_step_stale"].append(cos_step)
        curves["e0_locked"].append(cos_e0)
        du_curves["true_kv_accum"].append(row["du_true_kv_accum"])
        du_curves["one_step_stale"].append(row["du_one_step_stale"])
        du_curves["e0_locked"].append(row["du_e0_locked"])
        print(json.dumps(row, indent=2), flush=True)

    summary = {
        "dim": args.dim,
        "n_blocks": args.n_blocks,
        "gap": args.gap,
        "protocol": "true_kv_cache_delta_append",
        "checkpoint": args.checkpoint or None,
        "checkpoint_readonly": bool(args.checkpoint),
        "n_test": len(test_uids),
        "num_items": meta["num_items"],
        "max_seq_len": args.max_seq_len,
        "mean_cosine_true_kv_accum": float(np.mean(curves["true_kv_accum"][1:])),
        "min_cosine_true_kv_accum": float(np.min(curves["true_kv_accum"][1:])),
        "mean_cosine_one_step_stale": float(np.mean(curves["one_step_stale"][1:])),
        "mean_cosine_e0_locked": float(np.mean(curves["e0_locked"][1:])),
        "per_visit": per_visit,
        "curves": curves,
        "du_curves": du_curves,
    }
    print(
        "SUMMARY",
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("per_visit", "curves", "du_curves")
            },
            indent=2,
        ),
        flush=True,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "kv_accum_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    xs = list(range(0, args.min_visits))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, curves["true_kv_accum"], "o-", lw=2, label="true KV accum (frozen old KV)")
    ax.plot(xs, curves["one_step_stale"], "s--", label="one_step Enc(H, e_{v-1})")
    ax.plot(xs, curves["e0_locked"], "^--", label="e0_locked Enc(H, e0)")
    ax.plot(xs, curves["oracle"], "k:", label="oracle (full recompute)")
    ax.set_xlabel("visit")
    ax.set_ylabel("mean cosine(û, oracle)")
    ax.set_title(
        f"TRUE KV-cache accum d={args.dim}/b{args.n_blocks} gap={args.gap}\n"
        f"true_kv mean={summary['mean_cosine_true_kv_accum']:.3f} "
        f"min={summary['min_cosine_true_kv_accum']:.3f}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_kv_accum_vs_oracle.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(xs, du_curves["true_kv_accum"], "o-", label="‖Δu‖ true_kv")
    ax.plot(xs, du_curves["one_step_stale"], "s--", label="‖Δu‖ one_step")
    ax.plot(xs, du_curves["e0_locked"], "^--", label="‖Δu‖ e0_locked")
    ax.set_xlabel("visit")
    ax.set_ylabel("mean ‖û - oracle‖")
    ax.set_title("User-space drift (true KV cache)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "02_du_norm.png"), dpi=150)
    plt.close(fig)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
