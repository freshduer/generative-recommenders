#!/usr/bin/env python3
"""
True KV-cache accumulation under *stationary* item-embedding updates.

Fixes the broken freshness protocol in run_kuairand_kv_cache_visit_accum.py:
  - align data/vocab with v2 (1000 users, 80k items, prefixes_per_user=48)
  - exclude probe users from emb-update training (no probe leakage)
  - SampledSoftmax negatives=4096, T=0.05, emb_lr~1e-4, continuous AdamW
  - burn-in THEN define e0/prefill; gaps share the same optimizer+RNG
  - ranking target = next click AFTER the visit prefix (need >=201 tokens)
  - metrics: user cosine/L2, Top10 overlap, HR@10 (noisy), emb drift, cache staleness
  - mechanism: layer x birth-cohort K/V discrepancy vs full-encode oracle cache
  - sanity: no-update cosine~1, prefill~1, cache prefix immutability

Does NOT modify existing results or the anchor checkpoint (read-only + md5).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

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
import torch.nn.functional as F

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

_kvpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_kv_cache_visit_accum.py")
_kvspec = importlib.util.spec_from_file_location("kuai_kv", _kvpath)
assert _kvspec and _kvspec.loader
_kv = importlib.util.module_from_spec(_kvspec)
_kvspec.loader.exec_module(_kv)

build_hstu = _v.build_hstu
encode_with_emb = _v.encode_with_emb
freeze_non_embedding = _v.freeze_non_embedding
set_seed = _v.set_seed
normalize_t = _v.normalize_t
collate_batch = _v.collate_batch
pad_for_hstu = _v.pad_for_hstu

encode_prefill_cache = _kv.encode_prefill_cache
encode_append_tokens_true_kv = _kv.encode_append_tokens_true_kv
_clone_cache = _kv._clone_cache
CacheLayers = _kv.CacheLayers

ANCHOR_MD5_EXPECTED = "40f774d43c7ad55a318138d95a6d678e"


def file_md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_stationary_protocol(
    log_paths: Sequence[str],
    max_users: int,
    max_items: int,
    min_item_freq: int,
    max_seq_len: int,
    visit_len: int,
    n_visits: int,
    n_probe: int,
    prefixes_per_user: int,
    min_probe_tokens: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    Vocab = top max_users × most_common(max_items) with min_item_freq (v2).
    Probe = hottest long users with >= min_probe_tokens in-vocab clicks.
    Train prefixes = v2-style from NON-probe users only.
    Visits: cumulative prefixes of length visit_len, 2*visit_len, ...;
            target = next click AFTER prefix (not history[-1]).
    """
    frames = []
    for p in log_paths:
        print(f"loading {p}", flush=True)
        df = pd.read_csv(p, usecols=["user_id", "video_id", "time_ms", "is_click"])
        df = df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["user_id", "time_ms"])
    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    users = user_counts.head(max_users).index.tolist()
    df_vocab = df[df.user_id.isin(users)].copy()
    item_freq = Counter(df_vocab.video_id.tolist())
    keep = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep)}
    print(
        f"aligned vocab: users={len(users)} kept_items={len(item2id)} "
        f"(min_freq={min_item_freq}, max_items={max_items})",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df_vocab[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    # probe: hottest users with enough in-vocab tokens for full trajectory + target
    need_hist = visit_len * n_visits  # e.g. 200
    ranked = sorted(
        ((uid, len(seqs.get(int(uid), []))) for uid in users),
        key=lambda x: -x[1],
    )
    probe_uids: List[int] = []
    for uid, ntok in ranked:
        if ntok >= min_probe_tokens and ntok > need_hist:
            probe_uids.append(int(uid))
        if len(probe_uids) >= n_probe:
            break
    if len(probe_uids) < n_probe:
        raise RuntimeError(
            f"only found {len(probe_uids)} probe users with >= {min_probe_tokens} tokens"
        )
    probe_set = set(probe_uids)

    # visits for probes: history = first L tokens; target = token at index L
    visits_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for uid in probe_uids:
        pairs = seqs[uid]
        vs = []
        for v in range(n_visits):
            L = (v + 1) * visit_len
            assert L <= max_seq_len
            hist_pairs = pairs[:L]
            ids = [x[0] for x in hist_pairs]
            tss = [x[1] for x in hist_pairs]
            target = pairs[L][0]  # next click AFTER prefix
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": ids,
                    "history_ts": tss,
                    "target": int(target),
                    "prefix_len": L,
                    "n_clicks_seen": L,
                }
            )
        visits_by_user[int(uid)] = vs

    # train examples: v2-style prefixes from non-probe users
    train_examples: List[Dict[str, Any]] = []
    n_train_users = 0
    for uid in users:
        if int(uid) in probe_set:
            continue
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        if len(train_pairs) < 5:
            continue
        n_train_users += 1
        ids = [x[0] for x in train_pairs]
        tss = [x[1] for x in train_pairs]
        stride = max(1, len(ids) // prefixes_per_user)
        for t in range(4, len(ids), stride):
            hist = ids[:t]
            ts_hist = tss[:t]
            train_examples.append(
                {
                    "user_id": int(uid),
                    "history": hist[:-1],
                    "history_ts": ts_hist[:-1],
                    "target": hist[-1],
                }
            )

    meta = {
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "probe_click_counts": {str(u): int(len(seqs[u])) for u in probe_uids},
        "probe_raw_click_counts": {str(u): int(user_counts[u]) for u in probe_uids},
        "num_items": len(item2id),
        "n_users_vocab": len(users),
        "n_train_users": n_train_users,
        "n_train_examples": len(train_examples),
        "visit_len": visit_len,
        "n_visits": n_visits,
        "max_seq_len": max_seq_len,
        "prefixes_per_user": prefixes_per_user,
        "min_probe_tokens": min_probe_tokens,
        "probe_excluded_from_train": True,
        "vocab_aligned_v2": True,
    }
    print(json.dumps({k: v for k, v in meta.items() if "probe_" not in k or k == "n_probe"}, indent=2), flush=True)
    return meta, train_examples, visits_by_user


def safe_load_checkpoint(
    model: torch.nn.Module, ckpt_path: str, device: torch.device
) -> Dict[str, Any]:
    abs_ckpt = os.path.abspath(ckpt_path)
    if not os.path.isfile(abs_ckpt):
        raise FileNotFoundError(abs_ckpt)
    # refuse write permission check: open read-only
    state = torch.load(abs_ckpt, map_location=device, weights_only=False)
    sd = state.get("model_state_dict", state)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    info = {
        "path": abs_ckpt,
        "epoch": state.get("epoch"),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
    print(
        f"loaded checkpoint (read-only, strict) {abs_ckpt} "
        f"epoch={info['epoch']} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return info


def batch_from_visits(
    visits: List[Dict[str, Any]], max_seq: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(visits)
    past_ids = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    past_ts = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    targets = torch.zeros(B, dtype=torch.long, device=device)
    for i, ex in enumerate(visits):
        hist = ex["history"][-max_seq:]
        ts = ex["history_ts"][-max_seq:]
        L = len(hist)
        past_ids[i, :L] = torch.tensor(hist, dtype=torch.long, device=device)
        past_ts[i, :L] = torch.tensor(ts, dtype=torch.long, device=device)
        lengths[i] = L
        targets[i] = int(ex["target"])
    return past_ids, lengths, past_ts, targets


def cos_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((normalize_t(a.float()) * normalize_t(b.float())).sum(-1).mean())


def l2_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm(dim=-1).mean())


def per_user_cos(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    c = (normalize_t(a.float()) * normalize_t(b.float())).sum(-1)
    return [float(x) for x in c.cpu()]


def per_user_l2(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    d = (a.float() - b.float()).norm(dim=-1)
    return [float(x) for x in d.cpu()]


@torch.no_grad()
def full_catalog_topk(
    u: torch.Tensor, emb_table: torch.Tensor, k: int = 10
) -> torch.Tensor:
    """u: [B,D], emb_table: [V+1,D] with row0 pad. Returns item ids [B,k] (1-based)."""
    catalog = F.normalize(emb_table[1:].float(), dim=-1)
    u_n = F.normalize(u.float(), dim=-1)
    scores = u_n @ catalog.T  # [B, N]
    top = scores.topk(k, dim=-1).indices + 1
    return top


def jaccard_sets(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


def overlap_at_k(a: Sequence[int], b: Sequence[int]) -> float:
    return float(len(set(a) & set(b)) / max(len(a), 1))


@torch.no_grad()
def rank_of_target(u: torch.Tensor, emb_table: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    catalog = F.normalize(emb_table[1:].float(), dim=-1)
    u_n = F.normalize(u.float(), dim=-1)
    scores = u_n @ catalog.T
    target_idx = (targets - 1).clamp(min=0)
    tscore = scores.gather(1, target_idx.view(-1, 1)).squeeze(1)
    ranks = (scores > tscore.unsqueeze(1)).sum(dim=1) + 1
    return ranks


def emb_delta_stats(e_now: torch.Tensor, e_ref: torch.Tensor) -> Dict[str, float]:
    d = (e_now.float() - e_ref.float()).norm(dim=-1)
    # skip pad row 0
    d = d[1:]
    qs = torch.quantile(d, torch.tensor([0.5, 0.9, 0.99]))
    return {
        "mean": float(d.mean()),
        "median": float(qs[0]),
        "p90": float(qs[1]),
        "p99": float(qs[2]),
        "max": float(d.max()),
    }


def probe_history_emb_delta(
    e_now: torch.Tensor,
    e_ref: torch.Tensor,
    visits: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Mean ||Δe|| over tokens appearing in probe histories (token-weighted)."""
    deltas = []
    for ex in visits:
        for iid in ex["history"]:
            deltas.append(float((e_now[iid] - e_ref[iid]).norm()))
    if not deltas:
        return {"mean": 0.0, "n": 0}
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.9)),
        "n": int(arr.size),
    }


def relevant_item_emb_delta(
    e_now: torch.Tensor,
    e_ref: torch.Tensor,
    visits: List[Dict[str, Any]],
) -> Dict[str, float]:
    items = set()
    for ex in visits:
        items.update(ex["history"])
        items.add(int(ex["target"]))
    if not items:
        return {"mean": 0.0, "n": 0}
    d = torch.stack([(e_now[i] - e_ref[i]).norm() for i in items])
    return {"mean": float(d.mean()), "median": float(d.median()), "n": int(d.numel())}


def cache_staleness_stats(
    past_ids: torch.Tensor,
    lengths: torch.Tensor,
    birth_visit: torch.Tensor,
    emb_now: torch.Tensor,
    emb_snaps: List[torch.Tensor],
) -> Dict[str, Any]:
    """
    birth_visit[b, t] = visit index when token t entered cache.
    Staleness = ||e_now[item] - e_birth[item]|| averaged over cached tokens.
    """
    B, N = past_ids.shape
    vals: List[float] = []
    by_cohort: Dict[str, List[float]] = defaultdict(list)
    for b in range(B):
        L = int(lengths[b].item())
        for t in range(L):
            iid = int(past_ids[b, t].item())
            bv = int(birth_visit[b, t].item())
            e_b = emb_snaps[bv][iid]
            e_t = emb_now[iid]
            s = float((e_t.float() - e_b.float()).norm())
            vals.append(s)
            by_cohort[str(bv)].append(s)
    arr = np.asarray(vals, dtype=np.float64) if vals else np.zeros(1)
    cohort_mean = {k: float(np.mean(v)) for k, v in by_cohort.items()}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.9)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
        "n_tokens": int(len(vals)),
        "mean_by_birth_visit": cohort_mean,
    }


def check_prefix_immutability(
    cache_before_expand: CacheLayers,
    cache_after: CacheLayers,
    old_lengths: torch.Tensor,
    new_lengths: torch.Tensor,
    atol: float = 1e-5,
) -> Dict[str, float]:
    """
    After one-token (or multi-token) append, old positions' V/K must match.
    Compares pre-expand snapshot values remapped into post-expand layout.
    """
    old_off = torch.ops.fbgemm.asynchronous_complete_cumsum(old_lengths)
    new_off = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
    B = int(old_lengths.numel())
    max_abs_v = 0.0
    max_abs_k = 0.0
    for layer, ((v0, _q0, k0, _o0), (v1, _q1, k1, _o1)) in enumerate(
        zip(cache_before_expand, cache_after)
    ):
        for b in range(B):
            L = int(old_lengths[b].item())
            o0, o1 = int(old_off[b].item()), int(old_off[b + 1].item())
            n0 = int(new_off[b].item())
            if L > 0:
                diff_v = (v1[n0 : n0 + L] - v0[o0:o1]).abs().max()
                max_abs_v = max(max_abs_v, float(diff_v))
                diff_k = (k1[b, :L] - k0[b, :L]).abs().max()
                max_abs_k = max(max_abs_k, float(diff_k))
    ok = max_abs_v <= atol and max_abs_k <= atol
    return {
        "max_abs_diff_V": max_abs_v,
        "max_abs_diff_K": max_abs_k,
        "ok": bool(ok),
        "atol": atol,
    }


def extract_kv_at_positions(
    cache: CacheLayers, lengths: torch.Tensor
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Returns per-layer list of (K[B,Lmax,D], V[B,Lmax,Dv], out[B,Lmax,D])
    packed densely for positions 0..L-1 (pad beyond L).
    """
    B = int(lengths.numel())
    Lmax = int(lengths.max().item())
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
    out_layers = []
    for v, _pq, pk, o in cache:
        K = pk[:, :Lmax].contiguous()
        V = torch.zeros(B, Lmax, v.shape[-1], device=v.device, dtype=v.dtype)
        O = torch.zeros(B, Lmax, o.shape[-1], device=o.device, dtype=o.dtype)
        for b in range(B):
            L = int(lengths[b].item())
            s = int(offsets[b].item())
            if L > 0:
                V[b, :L] = v[s : s + L]
                O[b, :L] = o[s : s + L]
        out_layers.append((K, V, O))
    return out_layers


def kv_discrepancy_by_cohort(
    true_cache: CacheLayers,
    oracle_cache: CacheLayers,
    lengths: torch.Tensor,
    birth_visit: torch.Tensor,
    visit_len: int,
) -> Dict[str, Any]:
    """layer x birth_visit cohort: mean cosine / L2 for K and V (and out)."""
    true_l = extract_kv_at_positions(true_cache, lengths)
    ora_l = extract_kv_at_positions(oracle_cache, lengths)
    assert len(true_l) == len(ora_l)
    B = int(lengths.numel())
    n_layers = len(true_l)
    # cohorts = birth visits present
    result: Dict[str, Any] = {"layers": []}
    cos_k = np.zeros((n_layers, 8))
    cos_v = np.zeros((n_layers, 8))
    cos_o = np.zeros((n_layers, 8))
    l2_k = np.zeros((n_layers, 8))
    l2_v = np.zeros((n_layers, 8))
    cnt = np.zeros((n_layers, 8))

    for li, ((Kt, Vt, Ot), (Ko, Vo, Oo)) in enumerate(zip(true_l, ora_l)):
        assert Kt.shape == Ko.shape, f"K shape mismatch layer{li}: {Kt.shape} vs {Ko.shape}"
        assert Vt.shape == Vo.shape, f"V shape mismatch layer{li}: {Vt.shape} vs {Vo.shape}"
        for b in range(B):
            L = int(lengths[b].item())
            for t in range(L):
                bv = int(birth_visit[b, t].item())
                if bv >= 8:
                    continue
                ck = float(
                    F.cosine_similarity(
                        Kt[b, t].float().unsqueeze(0),
                        Ko[b, t].float().unsqueeze(0),
                    ).item()
                )
                cv = float(
                    F.cosine_similarity(
                        Vt[b, t].float().unsqueeze(0),
                        Vo[b, t].float().unsqueeze(0),
                    ).item()
                )
                co = float(
                    F.cosine_similarity(
                        Ot[b, t].float().unsqueeze(0),
                        Oo[b, t].float().unsqueeze(0),
                    ).item()
                )
                cos_k[li, bv] += ck
                cos_v[li, bv] += cv
                cos_o[li, bv] += co
                l2_k[li, bv] += float((Kt[b, t].float() - Ko[b, t].float()).norm())
                l2_v[li, bv] += float((Vt[b, t].float() - Vo[b, t].float()).norm())
                cnt[li, bv] += 1

    for li in range(n_layers):
        layer_row = {"layer": li, "cohorts": {}}
        for bv in range(8):
            if cnt[li, bv] <= 0:
                continue
            n = cnt[li, bv]
            layer_row["cohorts"][str(bv)] = {
                "n": int(n),
                "age_tokens_approx": int((visit_len) ),  # cohort width
                "cos_K": float(cos_k[li, bv] / n),
                "cos_V": float(cos_v[li, bv] / n),
                "cos_out": float(cos_o[li, bv] / n),
                "l2_K": float(l2_k[li, bv] / n),
                "l2_V": float(l2_v[li, bv] / n),
            }
        result["layers"].append(layer_row)

    # dense matrices for heatmap (layer x cohort), NaN where empty
    max_c = 0
    for li in range(n_layers):
        for bv in range(8):
            if cnt[li, bv] > 0:
                max_c = max(max_c, bv + 1)
    mat_k = np.full((n_layers, max_c), np.nan)
    mat_v = np.full((n_layers, max_c), np.nan)
    for li in range(n_layers):
        for bv in range(max_c):
            if cnt[li, bv] > 0:
                mat_k[li, bv] = cos_k[li, bv] / cnt[li, bv]
                mat_v[li, bv] = cos_v[li, bv] / cnt[li, bv]
    result["heatmap_cos_K"] = mat_k.tolist()
    result["heatmap_cos_V"] = mat_v.tolist()
    result["n_layers"] = n_layers
    result["n_cohorts"] = max_c
    return result


@torch.no_grad()
def encode_full_cache(
    model,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_ts: torch.Tensor,
    emb_table: torch.Tensor,
) -> Tuple[torch.Tensor, CacheLayers]:
    return encode_prefill_cache(model, past_ids, past_lengths, past_ts, emb_table)


def run_train_steps(
    model,
    opt,
    ar_loss,
    negatives,
    train_examples: List[Dict[str, Any]],
    rng: np.random.Generator,
    n_steps: int,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    phase: str,
    loss_log: List[Dict[str, Any]],
    global_step_start: int,
) -> int:
    """Continuous emb-only training; does NOT recreate optimizer."""
    model.eval()  # emb still has requires_grad; dense frozen
    step = 0
    gstep = global_step_start
    while step < n_steps:
        if len(train_examples) < batch_size:
            raise RuntimeError("too few train examples")
        idx = rng.choice(len(train_examples), size=batch_size, replace=False)
        batch = collate_batch(
            [train_examples[int(i)] for i in idx], max_seq_len, device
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
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()
        step += 1
        gstep += 1
        lv = float(loss.detach())
        if step == 1 or step == n_steps or step % 100 == 0:
            print(f"  [{phase}] {step}/{n_steps} (gstep={gstep}) loss={lv:.4f}", flush=True)
        if step == 1 or step == n_steps or step % 50 == 0:
            loss_log.append({"phase": phase, "step_in_phase": step, "global_step": gstep, "loss": lv})
    return gstep


def make_birth_visit(B: int, max_seq: int, visit_len: int, cur_visit: int, device) -> torch.Tensor:
    """birth_visit[b,t] = t // visit_len for t < (cur_visit+1)*visit_len."""
    bv = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    for v in range(cur_visit + 1):
        s, e = v * visit_len, (v + 1) * visit_len
        bv[:, s:e] = v
    return bv


def plot_results(out_dir: str, results: Dict[str, Any]) -> None:
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    visits = results["per_visit"]
    xs = [r["visit"] for r in visits]

    # A: visit → cosine + Top10 overlap, with emb drift twin axis
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(xs, [r["cosine_true_kv"] for r in visits], "o-", lw=2, label="true KV cos")
    ax.plot(xs, [r["top10_overlap"] for r in visits], "s--", label="Top10 overlap")
    ax.plot(xs, [r["top10_jaccard"] for r in visits], "^--", label="Top10 Jaccard")
    if any("cosine_rebuild" in r for r in visits):
        ax.plot(
            xs,
            [r.get("cosine_rebuild", np.nan) for r in visits],
            "d:",
            label="periodic rebuild cos",
        )
    ax.set_xlabel("visit")
    ax.set_ylabel("cosine / overlap")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(
        xs,
        [r["emb_delta_step"]["mean"] for r in visits],
        "x-",
        color="tab:red",
        alpha=0.7,
        label="emb Δ step mean",
    )
    ax2.plot(
        xs,
        [r["emb_delta_vs_e0"]["mean"] for r in visits],
        "+--",
        color="tab:orange",
        alpha=0.7,
        label="emb Δ vs e0 mean",
    )
    ax2.set_ylabel("mean ‖Δe‖")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=7, loc="best")
    ax.set_title("A: visit → user cosine / Top10 (+ emb drift)")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "A_visit_cosine_overlap_embdrift.png"), dpi=150)
    plt.close(fig)

    # B: staleness → error scatter
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    st = [r["cache_staleness"]["mean"] for r in visits]
    ax.scatter(st, [r["cosine_true_kv"] for r in visits], c="C0", s=60, label="cos")
    ax.scatter(st, [r["top10_overlap"] for r in visits], c="C1", s=60, marker="s", label="overlap")
    for r, s in zip(visits, st):
        ax.annotate(f"v{r['visit']}", (s, r["cosine_true_kv"]), fontsize=8)
    ax.set_xlabel("mean cumulative cache staleness ‖e_t - e_birth‖")
    ax.set_ylabel("cosine / Top10 overlap")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("B: cache staleness → error / overlap")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "B_staleness_scatter.png"), dpi=150)
    plt.close(fig)

    # C: layer × cohort K/V heatmaps (last visit with diagnostics)
    diag = None
    for r in reversed(visits):
        if r.get("kv_discrepancy") is not None:
            diag = r["kv_discrepancy"]
            break
    if diag is not None:
        for name, key in [("K", "heatmap_cos_K"), ("V", "heatmap_cos_V")]:
            mat = np.asarray(diag[key], dtype=np.float64)
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_xlabel("birth cohort (visit)")
            ax.set_ylabel("layer")
            ax.set_title(f"C: layer×cohort cos({name}) true-cache vs full-encode")
            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(
                os.path.join(plot_dir, f"C_layer_cohort_cos_{name}.png"), dpi=150
            )
            plt.close(fig)

    # D: no-update sanity
    nu = results.get("no_update_sanity", {})
    if nu.get("per_visit"):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        xs2 = [r["visit"] for r in nu["per_visit"]]
        ax.plot(xs2, [r["cosine"] for r in nu["per_visit"]], "o-", lw=2)
        ax.axhline(1.0, color="k", ls=":", lw=1)
        ax.set_ylim(0.95, 1.005)
        ax.set_xlabel("visit")
        ax.set_ylabel("cosine(true_kv, oracle) @ frozen emb")
        ax.set_title(
            f"D: no-update sanity (pass={nu.get('passed')}, "
            f"min={nu.get('min_cosine'):.6f})"
        )
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "D_no_update_sanity.png"), dpi=150)
        plt.close(fig)

    # loss trajectory
    loss_log = results.get("loss_trajectory", [])
    if loss_log:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.plot(
            [r["global_step"] for r in loss_log],
            [r["loss"] for r in loss_log],
            "-",
            lw=1.2,
        )
        ax.set_xlabel("global step")
        ax.set_ylabel("sampled-softmax loss")
        ax.set_title("Emb-only training loss (continuous optimizer)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "loss_trajectory.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description="True KV-cache accumulation under stationary item-emb updates (v2-aligned)."
    )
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
        default="results/freshness_sidecar/kuairand_true_kv_stationary_v2",
    )
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--visit-len", type=int, default=40)
    p.add_argument("--n-visits", type=int, default=5, help="40→80→…→200 ⇒ 5 visits")
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=48)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-negatives", type=int, default=4096)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--rebuild-every", type=int, default=2, help="0=disable periodic rebuild ref")
    p.add_argument("--sanity-cos-threshold", type=float, default=0.999)
    p.add_argument("--immutability-atol", type=float, default=1e-5)
    p.add_argument(
        "--expected-ckpt-md5",
        default=ANCHOR_MD5_EXPECTED,
        help="Empty string to skip expected-md5 assert",
    )
    args = p.parse_args()

    assert args.max_seq_len == args.visit_len * args.n_visits, (
        "no left-truncation: max_seq_len must equal visit_len * n_visits"
    )
    assert args.min_probe_tokens > args.max_seq_len, (
        "need at least one next-click beyond full history"
    )

    out_abs = os.path.abspath(args.output_dir)
    ckpt_abs = os.path.abspath(args.checkpoint)
    ckpt_dir = os.path.dirname(ckpt_abs)
    if out_abs == ckpt_dir or out_abs.startswith(ckpt_dir + os.sep):
        raise SystemExit(
            f"refuse to write under checkpoint dir {ckpt_dir}; choose different --output-dir"
        )
    if not os.path.isfile(ckpt_abs):
        raise SystemExit(f"checkpoint not found: {ckpt_abs}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    md5_before = file_md5(ckpt_abs)
    print(f"checkpoint md5 before load: {md5_before}", flush=True)
    if args.expected_ckpt_md5 and md5_before != args.expected_ckpt_md5:
        raise SystemExit(
            f"checkpoint md5 mismatch: got {md5_before}, expected {args.expected_ckpt_md5}"
        )

    meta, train_examples, visits_by_user = load_stationary_protocol(
        args.log_paths,
        args.max_users,
        args.max_items,
        args.min_item_freq,
        args.max_seq_len,
        args.visit_len,
        args.n_visits,
        args.n_probe,
        args.prefixes_per_user,
        args.min_probe_tokens,
    )
    probe_uids = meta["probe_user_ids"]
    assert all(u in visits_by_user for u in probe_uids)

    setup = {
        "args": vars(args),
        "meta": meta,
        "protocol": {
            "name": "true_kv_stationary_item_emb",
            "description": (
                "Freeze HSTU dense; emb-only SampledSoftmax updates with continuous "
                "AdamW. After burn-in define e0 + true KV prefill on first visit_len "
                "tokens. Each gap appends visit_len new tokens with CURRENT emb while "
                "freezing old K/V. Oracle = full recompute with current emb. "
                "Target = next click after prefix. No left-truncation."
            ),
            "checkpoint": ckpt_abs,
            "checkpoint_readonly": True,
            "checkpoint_md5_before": md5_before,
            "burn_in_then_e0": True,
            "continuous_optimizer": True,
            "probe_excluded_from_train": True,
            "serving_lengths": [args.visit_len * (i + 1) for i in range(args.n_visits)],
            "no_left_truncation": True,
        },
    }
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)

    if meta["num_items"] != args.max_items:
        print(
            f"WARNING: kept_items={meta['num_items']} != max_items={args.max_items}",
            flush=True,
        )

    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    ckpt_info = safe_load_checkpoint(model, ckpt_abs, device)
    md5_after_load = file_md5(ckpt_abs)
    print(f"checkpoint md5 after load: {md5_after_load}", flush=True)
    if md5_after_load != md5_before:
        raise SystemExit("FATAL: checkpoint file changed during load")

    n_emb = freeze_non_embedding(model)
    print(f"froze dense; trainable emb params={n_emb}", flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.emb_lr,
        weight_decay=args.weight_decay,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.softmax_temperature,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=meta["num_items"],
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, meta["num_items"] + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    rng = np.random.default_rng(args.seed)
    loss_log: List[Dict[str, Any]] = []
    global_step = 0

    print(f"=== burn-in {args.burn_in_steps} emb steps (same optimizer) ===", flush=True)
    global_step = run_train_steps(
        model,
        opt,
        ar_loss,
        negatives,
        train_examples,
        rng,
        args.burn_in_steps,
        args.batch_size,
        args.max_seq_len,
        device,
        "burn_in",
        loss_log,
        global_step,
    )

    emb_snaps: List[torch.Tensor] = [
        model._embedding_module._item_emb.weight.detach().cpu().clone()
    ]
    e0 = emb_snaps[0]

    # ---- no-update sanity (frozen e0 across all visits) ----
    print("=== no-update sanity (true KV append vs same-emb oracle) ===", flush=True)
    v0 = [visits_by_user[u][0] for u in probe_uids]
    ids0, lens0, ts0, _tgt0 = batch_from_visits(v0, args.max_seq_len, device)
    u_pre, cache_nu = encode_prefill_cache(model, ids0, lens0, ts0, e0)
    u_ora0 = encode_with_emb(model, ids0, lens0, ts0, e0)
    prefill_cos = cos_mean(u_pre, u_ora0)
    print(f"  prefill vs oracle cos={prefill_cos:.8f}", flush=True)
    if prefill_cos < args.sanity_cos_threshold:
        raise SystemExit(f"FAIL: prefill cosine {prefill_cos} < {args.sanity_cos_threshold}")

    nu_rows = [{"visit": 0, "cosine": prefill_cos, "l2": l2_mean(u_pre.cpu(), u_ora0.cpu())}]
    cur_len_nu = lens0.clone()
    cache_nu_run = cache_nu
    for v in range(1, args.n_visits):
        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _ = batch_from_visits(visits_now, args.max_seq_len, device)
        start_len = int(cur_len_nu[0].item())
        end_len = int(lens[0].item())
        assert end_len == start_len + args.visit_len
        cache_before = _clone_cache(cache_nu_run)
        old_lengths = cur_len_nu.clone()
        u_kv, cache_nu_run, cur_len_nu = encode_append_tokens_true_kv(
            model,
            cache_nu_run,
            cur_len_nu,
            ids,
            ts,
            e0,
            start_len=start_len,
            end_len=end_len,
        )
        imm = check_prefix_immutability(
            cache_before, cache_nu_run, old_lengths, cur_len_nu, atol=args.immutability_atol
        )
        if not imm["ok"]:
            raise SystemExit(f"FAIL: cache immutability in no-update sanity: {imm}")
        u_ora = encode_with_emb(model, ids, lens, ts, e0)
        c = cos_mean(u_kv.cpu(), u_ora.cpu())
        print(f"  no-update visit{v} cos={c:.8f} imm={imm}", flush=True)
        nu_rows.append({"visit": v, "cosine": c, "l2": l2_mean(u_kv.cpu(), u_ora.cpu()), "immutability": imm})
        if c < args.sanity_cos_threshold:
            raise SystemExit(
                f"FAIL: no-update sanity cosine {c} < {args.sanity_cos_threshold} at visit {v}"
            )
    no_update_sanity = {
        "passed": True,
        "min_cosine": float(min(r["cosine"] for r in nu_rows)),
        "prefill_cosine": prefill_cos,
        "per_visit": nu_rows,
        "note": "no emb update; true-KV append must match full oracle (~1)",
    }
    print(f"no-update sanity PASSED min_cos={no_update_sanity['min_cosine']:.8f}", flush=True)

    # ---- main stationary experiment ----
    print("=== main: true KV under emb updates ===", flush=True)
    u_kv, cache = encode_prefill_cache(model, ids0, lens0, ts0, e0)
    cur_lengths = lens0.clone()
    birth = make_birth_visit(
        len(probe_uids), args.max_seq_len, args.visit_len, 0, device
    )

    per_visit: List[Dict[str, Any]] = []
    # visit 0 metrics (fresh prefill)
    tgt0 = _tgt0
    top_kv0 = full_catalog_topk(u_kv.cpu(), e0, k=10)
    top_ora0 = full_catalog_topk(u_ora0.cpu(), e0, k=10)
    ranks_kv0 = rank_of_target(u_kv, e0.to(device), tgt0).cpu()
    ranks_ora0 = rank_of_target(u_ora0, e0.to(device), tgt0).cpu()
    overlaps0 = [
        overlap_at_k(top_kv0[i].tolist(), top_ora0[i].tolist())
        for i in range(len(probe_uids))
    ]
    jacs0 = [
        jaccard_sets(top_kv0[i].tolist(), top_ora0[i].tolist())
        for i in range(len(probe_uids))
    ]
    stale0 = cache_staleness_stats(ids0.cpu(), lens0.cpu(), birth.cpu(), e0, emb_snaps)
    row0 = {
        "visit": 0,
        "prefix_len": args.visit_len,
        "cosine_true_kv": 1.0,
        "l2_true_kv": 0.0,
        "per_user_cosine": [1.0] * len(probe_uids),
        "per_user_l2": [0.0] * len(probe_uids),
        "top10_overlap": float(np.mean(overlaps0)),
        "top10_jaccard": float(np.mean(jacs0)),
        "per_user_top10_overlap": overlaps0,
        "per_user_top10_jaccard": jacs0,
        "hr10_true_kv": float((ranks_kv0 <= 10).float().mean()),
        "hr10_oracle": float((ranks_ora0 <= 10).float().mean()),
        "mean_rank_true_kv": float(ranks_kv0.float().mean()),
        "mean_rank_oracle": float(ranks_ora0.float().mean()),
        "per_user_rank_true_kv": [int(x) for x in ranks_kv0],
        "per_user_rank_oracle": [int(x) for x in ranks_ora0],
        "hr_note": "full-catalog HR@10 on 40 probe users — high variance, interpret cautiously",
        "emb_delta_step": {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0},
        "emb_delta_vs_e0": {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0},
        "probe_history_delta_vs_e0": {"mean": 0.0, "n": 0},
        "relevant_item_delta_vs_e0": {"mean": 0.0, "n": 0},
        "cache_staleness": stale0,
        "kv_discrepancy": None,
        "immutability": {"ok": True, "note": "prefill"},
        "cosine_rebuild": 1.0,
    }
    per_visit.append(row0)
    print(json.dumps({k: row0[k] for k in ("visit", "cosine_true_kv", "top10_overlap", "hr10_true_kv", "hr10_oracle")}, indent=2), flush=True)

    for v in range(1, args.n_visits):
        print(
            f"--- gap {args.gap} steps → e_{v} (continuous optimizer, gstep={global_step}) ---",
            flush=True,
        )
        global_step = run_train_steps(
            model,
            opt,
            ar_loss,
            negatives,
            train_examples,
            rng,
            args.gap,
            args.batch_size,
            args.max_seq_len,
            device,
            f"gap_v{v}",
            loss_log,
            global_step,
        )
        emb_now = model._embedding_module._item_emb.weight.detach().cpu().clone()
        emb_snaps.append(emb_now)

        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, targets = batch_from_visits(visits_now, args.max_seq_len, device)
        start_len = int(cur_lengths[0].item())
        end_len = int(lens[0].item())
        assert torch.all(lens == end_len)
        assert torch.all(cur_lengths == start_len)
        assert end_len == start_len + args.visit_len

        cache_before = _clone_cache(cache)
        old_lengths = cur_lengths.clone()
        print(f"  true-KV append [{start_len},{end_len}) with e_{v}...", flush=True)
        u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
            model,
            cache,
            cur_lengths,
            ids,
            ts,
            emb_now,
            start_len=start_len,
            end_len=end_len,
        )
        imm = check_prefix_immutability(
            cache_before, cache, old_lengths, cur_lengths, atol=args.immutability_atol
        )
        print(f"  immutability: {imm}", flush=True)
        if not imm["ok"]:
            raise SystemExit(f"FAIL: cache prefix immutability: {imm}")

        # update birth map for newly appended tokens
        birth[:, start_len:end_len] = v

        u_kv_cpu = u_kv.cpu()
        u_oracle = encode_with_emb(model, ids, lens, ts, emb_now).cpu()

        # mechanism: full encode cache vs true cache
        _, oracle_cache = encode_full_cache(model, ids, lens, ts, emb_now)
        # lengths for cache extraction must match actual cached lengths (no pad slots)
        disc = kv_discrepancy_by_cohort(
            cache, oracle_cache, cur_lengths, birth, args.visit_len
        )

        top_kv = full_catalog_topk(u_kv_cpu, emb_now, k=10)
        top_ora = full_catalog_topk(u_oracle, emb_now, k=10)
        ranks_kv = rank_of_target(u_kv, emb_now.to(device), targets).cpu()
        ranks_ora = rank_of_target(
            encode_with_emb(model, ids, lens, ts, emb_now),
            emb_now.to(device),
            targets,
        ).cpu()
        overlaps = [
            overlap_at_k(top_kv[i].tolist(), top_ora[i].tolist())
            for i in range(len(probe_uids))
        ]
        jacs = [
            jaccard_sets(top_kv[i].tolist(), top_ora[i].tolist())
            for i in range(len(probe_uids))
        ]

        stale = cache_staleness_stats(
            ids.cpu(), lens.cpu(), birth.cpu(), emb_now, emb_snaps
        )
        d_step = emb_delta_stats(emb_now, emb_snaps[v - 1])
        d_e0 = emb_delta_stats(emb_now, emb_snaps[0])
        d_hist = probe_history_emb_delta(emb_now, emb_snaps[0], visits_now)
        d_rel = relevant_item_emb_delta(emb_now, emb_snaps[0], visits_now)

        row: Dict[str, Any] = {
            "visit": v,
            "prefix_len": end_len,
            "cosine_true_kv": cos_mean(u_kv_cpu, u_oracle),
            "l2_true_kv": l2_mean(u_kv_cpu, u_oracle),
            "per_user_cosine": per_user_cos(u_kv_cpu, u_oracle),
            "per_user_l2": per_user_l2(u_kv_cpu, u_oracle),
            "top10_overlap": float(np.mean(overlaps)),
            "top10_jaccard": float(np.mean(jacs)),
            "per_user_top10_overlap": overlaps,
            "per_user_top10_jaccard": jacs,
            "hr10_true_kv": float((ranks_kv <= 10).float().mean()),
            "hr10_oracle": float((ranks_ora <= 10).float().mean()),
            "mean_rank_true_kv": float(ranks_kv.float().mean()),
            "mean_rank_oracle": float(ranks_ora.float().mean()),
            "per_user_rank_true_kv": [int(x) for x in ranks_kv],
            "per_user_rank_oracle": [int(x) for x in ranks_ora],
            "hr_note": "full-catalog HR@10 on 40 probe users — high variance, interpret cautiously",
            "emb_delta_step": d_step,
            "emb_delta_vs_e0": d_e0,
            "probe_history_delta_vs_e0": d_hist,
            "relevant_item_delta_vs_e0": d_rel,
            "cache_staleness": stale,
            "kv_discrepancy": disc,
            "immutability": imm,
            "global_step": global_step,
        }

        if args.rebuild_every > 0 and v % args.rebuild_every == 0:
            u_reb, _ = encode_prefill_cache(model, ids, lens, ts, emb_now)
            row["cosine_rebuild"] = cos_mean(u_reb.cpu(), u_oracle)
            row["l2_rebuild"] = l2_mean(u_reb.cpu(), u_oracle)
            print(
                f"  periodic rebuild cos vs oracle={row['cosine_rebuild']:.6f}",
                flush=True,
            )

        per_visit.append(row)
        print(
            json.dumps(
                {
                    "visit": v,
                    "cosine_true_kv": row["cosine_true_kv"],
                    "l2_true_kv": row["l2_true_kv"],
                    "top10_overlap": row["top10_overlap"],
                    "staleness_mean": stale["mean"],
                    "emb_delta_vs_e0_mean": d_e0["mean"],
                    "hr10_true_kv": row["hr10_true_kv"],
                    "hr10_oracle": row["hr10_oracle"],
                },
                indent=2,
            ),
            flush=True,
        )

    md5_end = file_md5(ckpt_abs)
    print(f"checkpoint md5 at end: {md5_end}", flush=True)
    if md5_end != md5_before:
        raise SystemExit("FATAL: checkpoint file changed during experiment")

    results = {
        "protocol": setup["protocol"],
        "checkpoint_info": ckpt_info,
        "checkpoint_md5_before": md5_before,
        "checkpoint_md5_after_load": md5_after_load,
        "checkpoint_md5_end": md5_end,
        "checkpoint_readonly": True,
        "training": {
            "burn_in_steps": args.burn_in_steps,
            "gap": args.gap,
            "emb_lr": args.emb_lr,
            "weight_decay": args.weight_decay,
            "num_negatives": args.num_negatives,
            "softmax_temperature": args.softmax_temperature,
            "batch_size": args.batch_size,
            "continuous_optimizer": True,
            "n_train_examples": meta["n_train_examples"],
            "n_train_users": meta["n_train_users"],
            "final_global_step": global_step,
        },
        "no_update_sanity": no_update_sanity,
        "loss_trajectory": loss_log,
        "per_visit": per_visit,
        "probe_user_ids": probe_uids,
        "interpretation_note": (
            "Do not assume monotonic drift. Compare error vs cumulative cache "
            "staleness; last-token / residual / recent attention may dominate."
        ),
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    plot_results(args.output_dir, results)
    print("DONE", flush=True)
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "min_no_update_cos": no_update_sanity["min_cosine"],
                "visits": [
                    {
                        "v": r["visit"],
                        "cos": r["cosine_true_kv"],
                        "overlap": r["top10_overlap"],
                        "staleness": r["cache_staleness"]["mean"],
                    }
                    for r in per_visit
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
