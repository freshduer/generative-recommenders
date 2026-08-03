#!/usr/bin/env python3
"""Chronological item-wise stale-KV versus full-recompute experiment on KuaiRand."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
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
from kuairand_temporal_common import (
    DEFAULT_ONLINE_LOG,
    load_manifest,
    prepare_online_data,
)


def load_script(name: str, filename: str):
    path = os.path.join(REPO_ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_visit = load_script("temporal_visit_helpers", "run_kuairand_user_visit_motivation.py")
_cache = load_script("temporal_cache_helpers", "run_kuairand_kv_cache_visit_accum.py")

build_hstu = _visit.build_hstu
collate_batch = _visit.collate_batch
encode_with_emb = _visit.encode_with_emb
freeze_non_embedding = _visit.freeze_non_embedding
normalize_t = _visit.normalize_t
set_seed = _visit.set_seed
encode_prefill_cache = _cache.encode_prefill_cache
encode_append_tokens_true_kv = _cache.encode_append_tokens_true_kv
clone_cache = _cache._clone_cache
CacheLayers = _cache.CacheLayers


def file_md5(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def checkpoint_state(path: str, device: torch.device) -> Dict[str, Any]:
    state = torch.load(path, map_location=device, weights_only=False)
    return state


@dataclass
class ProbeState:
    user_id: int
    ids: torch.Tensor
    timestamps: torch.Tensor
    length: torch.Tensor
    cache: CacheLayers
    periodic_cache: CacheLayers
    birth_embeddings: torch.Tensor
    appends: int = 0


def make_sequence_tensors(
    pairs: Sequence[Tuple[int, int]],
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    timestamps = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    kept = list(pairs)[-max_seq_len:]
    length = len(kept)
    if length:
        ids[0, :length] = torch.tensor([x[0] for x in kept], device=device)
        timestamps[0, :length] = torch.tensor([x[1] for x in kept], device=device)
    return ids, timestamps, torch.tensor([length], dtype=torch.long, device=device)


def cache_prefix_max_diff(
    before: CacheLayers,
    after: CacheLayers,
    old_length: int,
) -> float:
    max_diff = 0.0
    for (v0, _q0, k0, o0), (v1, _q1, k1, o1) in zip(before, after):
        if old_length:
            max_diff = max(
                max_diff,
                float((v1[:old_length] - v0[:old_length]).abs().max()),
                float((k1[:, :old_length] - k0[:, :old_length]).abs().max()),
                float((o1[:old_length] - o0[:old_length]).abs().max()),
            )
    return max_diff


def run_frozen_sanity(
    model,
    anchor_seqs: Dict[int, List[Tuple[int, int]]],
    online_seqs: Dict[int, List[Tuple[int, int]]],
    probe_uids: Sequence[int],
    emb: torch.Tensor,
    prefill_len: int,
    sanity_appends: int,
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    cosines: List[float] = []
    max_prefix_diff = 0.0
    for uid in probe_uids:
        prefill = anchor_seqs[uid][-prefill_len:]
        ids, ts, length = make_sequence_tensors(prefill, max_seq_len, device)
        _u, cache = encode_prefill_cache(model, ids, length, ts, emb)
        for item_id, event_ts in online_seqs[uid][:sanity_appends]:
            old_len = int(length.item())
            ids[0, old_len] = int(item_id)
            ts[0, old_len] = int(event_ts)
            before = clone_cache(cache)
            u_cache, cache, length = encode_append_tokens_true_kv(
                model,
                cache,
                length,
                ids,
                ts,
                emb,
                start_len=old_len,
                end_len=old_len + 1,
            )
            max_prefix_diff = max(
                max_prefix_diff, cache_prefix_max_diff(before, cache, old_len)
            )
            u_oracle = encode_with_emb(model, ids, length, ts, emb)
            cosines.append(float((u_cache * u_oracle).sum()))
    return {
        "n_comparisons": len(cosines),
        "min_cosine": min(cosines) if cosines else 1.0,
        "mean_cosine": float(np.mean(cosines)) if cosines else 1.0,
        "max_prefix_cache_abs_diff": max_prefix_diff,
    }


def online_embedding_step(
    model,
    optimizer,
    ar_loss,
    negatives,
    examples: Sequence[Dict[str, Any]],
    max_seq_len: int,
    device: torch.device,
) -> float:
    model.eval()
    batch = collate_batch(list(examples), max_seq_len, device)
    past_ids = batch["past_ids"].clone()
    past_ts = batch["past_ts"].clone()
    lengths = batch["lengths"]
    _, width = past_ids.shape
    target_pos = lengths.clamp(max=width - 1)
    past_ids.scatter_(1, target_pos.view(-1, 1), batch["targets"].view(-1, 1))
    last_ts = past_ts.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
    past_ts.scatter_(1, target_pos.view(-1, 1), last_ts + 1)
    supervised_lengths = (lengths + 1).clamp(max=width)

    optimizer.zero_grad(set_to_none=True)
    input_emb = model.get_item_embeddings(past_ids)
    sequence_emb = model(
        past_lengths=supervised_lengths,
        past_ids=past_ids,
        past_embeddings=input_emb,
        past_payloads={"timestamps": past_ts},
    )
    negatives._item_emb = model._embedding_module._item_emb
    mask = past_ids[:, 1:] != 0
    loss, _ = ar_loss(
        lengths=supervised_lengths,
        output_embeddings=sequence_emb[:, :-1, :],
        supervision_ids=past_ids[:, 1:],
        supervision_embeddings=input_emb[:, 1:, :],
        supervision_weights=mask.float(),
        negatives_sampler=negatives,
        timestamps=past_ts,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0
    )
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def sampled_ranking_metrics(
    u_cache: torch.Tensor,
    u_oracle: torch.Tensor,
    target: int,
    negatives: torch.Tensor,
    emb_table: torch.Tensor,
) -> Dict[str, float]:
    target_t = torch.tensor([target], dtype=torch.long, device=emb_table.device)
    neg = negatives.to(emb_table.device)
    neg = torch.where(neg == target, (neg % (emb_table.shape[0] - 1)) + 1, neg)
    candidate_ids = torch.cat([target_t, neg])
    candidate_emb = F.normalize(emb_table[candidate_ids].float(), dim=-1)
    stale_scores = normalize_t(u_cache.float()) @ candidate_emb.T
    oracle_scores = normalize_t(u_oracle.float()) @ candidate_emb.T
    stale_scores = stale_scores.view(-1)
    oracle_scores = oracle_scores.view(-1)
    stale_rank = int(1 + (stale_scores[1:] >= stale_scores[0]).sum())
    oracle_rank = int(1 + (oracle_scores[1:] >= oracle_scores[0]).sum())
    k = min(10, candidate_ids.numel())
    stale_top = set(stale_scores.topk(k).indices.tolist())
    oracle_top = set(oracle_scores.topk(k).indices.tolist())
    intersection = len(stale_top & oracle_top)
    union = len(stale_top | oracle_top)
    return {
        "sampled_rank_cache": stale_rank,
        "sampled_rank_oracle": oracle_rank,
        "sampled_hr10_cache": float(stale_rank <= 10),
        "sampled_hr10_oracle": float(oracle_rank <= 10),
        "sampled_ndcg10_cache": (
            1.0 / math.log2(stale_rank + 1) if stale_rank <= 10 else 0.0
        ),
        "sampled_ndcg10_oracle": (
            1.0 / math.log2(oracle_rank + 1) if oracle_rank <= 10 else 0.0
        ),
        "top10_overlap": intersection / float(k),
        "top10_jaccard": intersection / float(max(union, 1)),
        "candidate_score_rmse": float(
            torch.sqrt(torch.mean((stale_scores - oracle_scores) ** 2))
        ),
    }


@torch.no_grad()
def staleness_metrics(
    state: ProbeState,
    emb_table: torch.Tensor,
    positive_touches: Counter,
) -> Dict[str, float]:
    length = int(state.length.item())
    ids = state.ids[0, :length]
    current = emb_table[ids].detach().float().cpu()
    birth = state.birth_embeddings[:length].float()
    delta = (current - birth).norm(dim=-1)
    recency_weights = torch.arange(1, length + 1, dtype=torch.float32)
    recency_weights /= recency_weights.sum().clamp_min(1e-12)
    touched = torch.tensor(
        [positive_touches[int(item)] > 0 for item in ids.cpu().tolist()],
        dtype=torch.float32,
    )
    return {
        "staleness_mean": float(delta.mean()),
        "staleness_p90": float(torch.quantile(delta, 0.9)),
        "staleness_max": float(delta.max()),
        "staleness_recency_weighted": float((delta * recency_weights).sum()),
        "changed_token_fraction": float((delta > 1e-8).float().mean()),
        "positive_touched_token_fraction": float(touched.mean()),
    }


def bootstrap_mean_ci(
    values: Sequence[float], rng: np.random.Generator, n_bootstrap: int = 1000
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        value = float(arr[0]) if arr.size else float("nan")
        return value, value
    indices = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    means = arr[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def aggregate_rows(rows: Sequence[Dict[str, Any]], seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_index: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_index[int(row["interaction_index"])].append(row)
    per_interaction = []
    metrics = [
        "one_minus_cosine",
        "angular_error_deg",
        "relative_l2",
        "top10_overlap",
        "candidate_score_rmse",
        "staleness_mean",
        "staleness_recency_weighted",
        "changed_token_fraction",
    ]
    for idx in sorted(by_index):
        group = by_index[idx]
        record: Dict[str, Any] = {
            "interaction_index": idx,
            "n_users": len(group),
            "optimizer_steps_mean": float(
                np.mean([x["optimizer_step"] for x in group])
            ),
        }
        for metric in metrics:
            values = [float(x[metric]) for x in group]
            lo, hi = bootstrap_mean_ci(values, rng)
            record[metric] = float(np.mean(values))
            record[f"{metric}_ci95"] = [lo, hi]
            record[f"{metric}_p90"] = float(np.quantile(values, 0.9))
        per_interaction.append(record)

    frame = pd.DataFrame(rows)
    correlations = {}
    for signal in [
        "staleness_mean",
        "staleness_recency_weighted",
        "changed_token_fraction",
    ]:
        correlations[f"{signal}_vs_one_minus_cosine_spearman"] = float(
            frame[signal].corr(frame["one_minus_cosine"], method="spearman")
        )
        correlations[f"{signal}_vs_score_rmse_spearman"] = float(
            frame[signal].corr(frame["candidate_score_rmse"], method="spearman")
        )
    return {"per_interaction": per_interaction, "correlations": correlations}


def plot_results(
    output_dir: str,
    aggregate: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
) -> None:
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    agg = aggregate["per_interaction"]
    x = np.asarray([r["interaction_index"] for r in agg])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, metric, label in [
        (axes[0], "one_minus_cosine", "1 - cosine"),
        (axes[1], "angular_error_deg", "Angular error (degrees)"),
    ]:
        y = np.asarray([r[metric] for r in agg])
        ci = np.asarray([r[f"{metric}_ci95"] for r in agg])
        ax.plot(x, y, lw=1.8)
        ax.fill_between(x, ci[:, 0], ci[:, 1], alpha=0.2)
        ax.set_xlabel("New video interactions per probe user")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Stale-KV user embedding error vs full-recompute oracle")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_user_error_by_interaction.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, metric, label in [
        (axes[0], "top10_overlap", "Sampled Top-10 overlap"),
        (axes[1], "candidate_score_rmse", "Candidate score RMSE"),
    ]:
        y = np.asarray([r[metric] for r in agg])
        ci = np.asarray([r[f"{metric}_ci95"] for r in agg])
        ax.plot(x, y, lw=1.8)
        ax.fill_between(x, ci[:, 0], ci[:, 1], alpha=0.2)
        ax.set_xlabel("New video interactions per probe user")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Ranking disagreement vs full-recompute oracle")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "02_ranking_by_interaction.png"), dpi=160)
    plt.close(fig)

    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].scatter(
        frame["staleness_mean"],
        frame["one_minus_cosine"],
        s=5,
        alpha=0.25,
    )
    axes[0].set_xlabel("Mean cached-token embedding drift (L2)")
    axes[0].set_ylabel("1 - cosine(cache, oracle)")
    axes[1].scatter(
        frame["staleness_mean"],
        frame["candidate_score_rmse"],
        s=5,
        alpha=0.25,
    )
    axes[1].set_xlabel("Mean cached-token embedding drift (L2)")
    axes[1].set_ylabel("Candidate score RMSE")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Measured cache staleness and downstream error")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_staleness_vs_error.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(
        x,
        [r["changed_token_fraction"] for r in agg],
        label="actually changed token fraction",
    )
    ax.plot(
        x,
        [
            np.mean(
                [
                    row["positive_touched_token_fraction"]
                    for row in rows
                    if row["interaction_index"] == int(idx)
                ]
            )
            for idx in x
        ],
        label="positive-touched token fraction",
    )
    ax.set_xlabel("New video interactions per probe user")
    ax.set_ylabel("Fraction of cached positions")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("Was the probe history actually updated?")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "04_history_update_coverage.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--online-log", default=DEFAULT_ONLINE_LOG)
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_temporal_itemwise_kv",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument("--prefill-len", type=int, default=40)
    p.add_argument("--max-appends", type=int, default=160)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--online-batch-size", type=int, default=64)
    p.add_argument("--online-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-negatives-train", type=int, default=4096)
    p.add_argument("--num-negatives-eval", type=int, default=999)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--periodic-rebuild-every", type=int, default=40)
    p.add_argument("--sanity-appends", type=int, default=5)
    p.add_argument("--diagnostic-every", type=int, default=20)
    p.add_argument(
        "--max-online-rows",
        type=int,
        default=0,
        help="Read at most this many online rows (smoke tests only; 0=all).",
    )
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item2id, manifest_meta = load_manifest(args.manifest)
    max_seq_len = int(manifest_meta["max_seq_len"])
    if args.prefill_len + args.max_appends > max_seq_len:
        raise ValueError("prefill_len + max_appends must not exceed max_seq_len")

    online_df, anchor_seqs, online_seqs, probe_uids, online_meta = (
        prepare_online_data(
            online_log=args.online_log,
            item2id=item2id,
            manifest_meta=manifest_meta,
            prefill_len=args.prefill_len,
            max_appends=args.max_appends,
            n_probe=args.n_probe,
            max_rows=args.max_online_rows,
        )
    )
    model = build_hstu(
        num_items=int(manifest_meta["num_items"]),
        max_seq=max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    checkpoint = checkpoint_state(args.checkpoint, device)
    model.load_state_dict(
        checkpoint.get("model_state_dict", checkpoint), strict=True
    )
    checkpoint_hash = file_md5(args.checkpoint)
    freeze_non_embedding(model)
    emb_table = model._embedding_module._item_emb.weight

    frozen_sanity = run_frozen_sanity(
        model=model,
        anchor_seqs=anchor_seqs,
        online_seqs=online_seqs,
        probe_uids=probe_uids,
        emb=emb_table.detach(),
        prefill_len=args.prefill_len,
        sanity_appends=min(args.sanity_appends, args.max_appends),
        max_seq_len=max_seq_len,
        device=device,
    )
    print(f"frozen sanity: {frozen_sanity}", flush=True)
    if frozen_sanity["min_cosine"] < 0.999:
        raise RuntimeError(f"frozen sanity failed: {frozen_sanity}")
    if frozen_sanity["max_prefix_cache_abs_diff"] > 1e-5:
        raise RuntimeError(f"cache immutability failed: {frozen_sanity}")

    probes: Dict[int, ProbeState] = {}
    e0 = emb_table.detach()
    for uid in probe_uids:
        prefill = anchor_seqs[uid][-args.prefill_len :]
        ids, timestamps, length = make_sequence_tensors(
            prefill, max_seq_len, device
        )
        _u, cache = encode_prefill_cache(model, ids, length, timestamps, e0)
        birth = torch.zeros(max_seq_len, args.dim, dtype=torch.float32)
        birth[: args.prefill_len] = e0[ids[0, : args.prefill_len]].float().cpu()
        probes[uid] = ProbeState(
            user_id=uid,
            ids=ids,
            timestamps=timestamps,
            length=length,
            cache=cache,
            periodic_cache=clone_cache(cache),
            birth_embeddings=birth,
        )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.online_lr,
        weight_decay=args.weight_decay,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives_train,
        softmax_temperature=args.softmax_temperature,
        model=model,
    ).to(device)
    negatives_sampler = LocalNegativesSampler(
        num_items=int(manifest_meta["num_items"]),
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, int(manifest_meta["num_items"]) + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    eval_generator = torch.Generator(device="cpu")
    eval_generator.manual_seed(args.seed + 91)
    eval_negatives = {
        uid: torch.randint(
            1,
            int(manifest_meta["num_items"]) + 1,
            (args.num_negatives_eval,),
            generator=eval_generator,
        )
        for uid in probe_uids
    }

    history: Dict[int, List[Tuple[int, int]]] = {
        int(uid): list(pairs)[-max_seq_len:]
        for uid, pairs in anchor_seqs.items()
    }
    probe_set = set(probe_uids)
    pending: List[Dict[str, Any]] = []
    positive_touches: Counter = Counter()
    rows: List[Dict[str, Any]] = []
    loss_log: List[Dict[str, Any]] = []
    optimizer_step = 0
    probe_events = 0

    jsonl_path = os.path.join(args.output_dir, "per_event.jsonl")
    with open(jsonl_path, "w") as event_file:
        for event in online_df.itertuples(index=False):
            uid = int(event.user_id)
            item_id = int(event.item_id)
            event_ts = int(event.time_ms)

            if uid not in probe_set:
                user_history = history.setdefault(uid, [])
                if len(user_history) >= 3:
                    kept = user_history[-(max_seq_len - 1) :]
                    pending.append(
                        {
                            "user_id": uid,
                            "history": [x[0] for x in kept],
                            "history_ts": [x[1] for x in kept],
                            "target": item_id,
                        }
                    )
                    positive_touches[item_id] += 1
                user_history.append((item_id, event_ts))
                if len(user_history) > max_seq_len:
                    del user_history[: len(user_history) - max_seq_len]
                if len(pending) >= args.online_batch_size:
                    batch = pending[: args.online_batch_size]
                    del pending[: args.online_batch_size]
                    loss = online_embedding_step(
                        model,
                        optimizer,
                        ar_loss,
                        negatives_sampler,
                        batch,
                        max_seq_len,
                        device,
                    )
                    optimizer_step += 1
                    if optimizer_step == 1 or optimizer_step % 50 == 0:
                        loss_log.append(
                            {"optimizer_step": optimizer_step, "loss": loss}
                        )
                continue

            probe = probes[uid]
            if probe.appends >= args.max_appends:
                continue
            sequence = online_seqs[uid]
            expected_item, _expected_ts = sequence[probe.appends]
            if item_id != expected_item:
                raise RuntimeError(
                    f"probe stream mismatch user={uid} index={probe.appends}: "
                    f"{item_id} != {expected_item}"
                )
            target = int(sequence[probe.appends + 1][0])
            old_len = int(probe.length.item())
            probe.ids[0, old_len] = item_id
            probe.timestamps[0, old_len] = event_ts

            before = (
                clone_cache(probe.cache)
                if probe.appends == 0
                or (probe.appends + 1) % args.diagnostic_every == 0
                else None
            )
            u_cache, probe.cache, probe.length = encode_append_tokens_true_kv(
                model,
                probe.cache,
                probe.length,
                probe.ids,
                probe.timestamps,
                emb_table.detach(),
                start_len=old_len,
                end_len=old_len + 1,
            )
            periodic_length = torch.tensor(
                [old_len], dtype=torch.long, device=device
            )
            u_periodic, probe.periodic_cache, _ = encode_append_tokens_true_kv(
                model,
                probe.periodic_cache,
                periodic_length,
                probe.ids,
                probe.timestamps,
                emb_table.detach(),
                start_len=old_len,
                end_len=old_len + 1,
            )
            interaction_index = probe.appends + 1
            if (
                args.periodic_rebuild_every > 0
                and interaction_index % args.periodic_rebuild_every == 0
            ):
                u_periodic, probe.periodic_cache = encode_prefill_cache(
                    model,
                    probe.ids,
                    probe.length,
                    probe.timestamps,
                    emb_table.detach(),
                )

            u_oracle = encode_with_emb(
                model,
                probe.ids,
                probe.length,
                probe.timestamps,
                emb_table.detach(),
            )
            probe.birth_embeddings[old_len] = emb_table[item_id].detach().float().cpu()
            cosine = float((normalize_t(u_cache) * normalize_t(u_oracle)).sum())
            cosine = min(max(cosine, -1.0), 1.0)
            l2 = float((u_cache.float() - u_oracle.float()).norm())
            oracle_norm = float(u_oracle.float().norm())
            record: Dict[str, Any] = {
                "user_id": uid,
                "interaction_index": interaction_index,
                "sequence_length": int(probe.length.item()),
                "event_time_ms": event_ts,
                "optimizer_step": optimizer_step,
                "pending_background_examples": len(pending),
                "cosine": cosine,
                "one_minus_cosine": 1.0 - cosine,
                "angular_error_deg": math.degrees(math.acos(cosine)),
                "l2": l2,
                "relative_l2": l2 / max(oracle_norm, 1e-12),
                "periodic_cosine": float(
                    (normalize_t(u_periodic) * normalize_t(u_oracle)).sum()
                ),
                **staleness_metrics(probe, emb_table, positive_touches),
                **sampled_ranking_metrics(
                    u_cache,
                    u_oracle,
                    target,
                    eval_negatives[uid],
                    emb_table,
                ),
            }
            if before is not None:
                record["prefix_cache_max_abs_diff"] = cache_prefix_max_diff(
                    before, probe.cache, old_len
                )
            rows.append(record)
            event_file.write(json.dumps(record) + "\n")
            event_file.flush()
            probe.appends += 1
            probe_events += 1
            if probe_events == 1 or probe_events % 100 == 0:
                print(
                    f"probe_events={probe_events} user={uid} i={interaction_index} "
                    f"opt={optimizer_step} 1-cos={record['one_minus_cosine']:.6g} "
                    f"overlap={record['top10_overlap']:.3f} "
                    f"stale={record['staleness_mean']:.5f}",
                    flush=True,
                )
            if all(x.appends >= args.max_appends for x in probes.values()):
                break

    incomplete = {
        uid: probe_state.appends
        for uid, probe_state in probes.items()
        if probe_state.appends < args.max_appends
    }
    if incomplete:
        raise RuntimeError(f"incomplete probe trajectories: {incomplete}")

    aggregate = aggregate_rows(rows, args.seed)
    setup = {
        "args": vars(args),
        "manifest_meta": manifest_meta,
        "online_meta": online_meta,
        "checkpoint_md5": checkpoint_hash,
        "checkpoint_epoch": (
            checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
        ),
        "frozen_sanity": frozen_sanity,
        "protocol": (
            "Anchor HSTU trained before cutoff; online events sorted by time_ms. "
            "Non-probe events update item embeddings in natural micro-batches; "
            "each probe click appends one current-embedding token to immutable old "
            "KV and is compared immediately with a current-embedding full encode."
        ),
    }
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(
            {
                "setup": setup,
                "aggregate": aggregate,
                "loss_log": loss_log,
                "n_rows": len(rows),
                "interpretation": (
                    "A large drift is not assumed. Claim progressive divergence only "
                    "when early/late confidence intervals separate and measured "
                    "staleness correlates with representation or ranking error."
                ),
            },
            f,
            indent=2,
        )
    plot_results(args.output_dir, aggregate, rows)
    print(json.dumps(aggregate["correlations"], indent=2), flush=True)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
