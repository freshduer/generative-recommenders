#!/usr/bin/env python3
"""Train an attention sidecar on frozen-KV drift from embedding-only updates.

Dense HSTU weights stay frozen. Item embeddings are trained one click at a time.
Historical KV is frozen; the oracle fully recomputes the user vector on the
current item table. Optional --isolated-users resets the item table for each
user so visit-1 angle starts at ~0 and then grows with that user's updates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import (  # noqa: E402
    DEFAULT_ANCHOR_LOG,
    DEFAULT_ONLINE_LOG,
    load_manifest,
    load_positive_clicks,
    sha256_file,
)
from metrics import evaluate_embedding, sampled_target_metrics  # noqa: E402
from modeling import (  # noqa: E402
    append_probe,
    dense_sha256,
    encode_with_embedding_table,
    initialize_probe,
    sample_without_replacement,
)
from run_visit_angle import (  # noqa: E402
    angle_deg,
    build_trainables,
    json_dump,
    make_example,
    mapped_clicks,
    select_users,
    train_one_click,
)
from sidecar import (  # noqa: E402
    RecencyDeltaAttention,
    apply_correction,
    make_transition_sample,
    model_forward,
    normalize,
    stack_transition_samples,
    train_sidecar,
)

PINNED_EVAL_USERS = [762, 204, 566, 150, 27, 904, 552, 142]


def split_users(
    ranked: Sequence[int],
    *,
    n_train: int,
    n_eval: int,
    seed: int,
    pinned: Sequence[int],
) -> Tuple[List[int], List[int]]:
    ranked_set = set(ranked)
    pinned_eval = [uid for uid in pinned if uid in ranked_set]
    if len(pinned_eval) > n_eval:
        raise ValueError("pinned eval users exceed n_eval")
    rest = [uid for uid in ranked if uid not in pinned_eval]
    need = n_eval - len(pinned_eval)
    rng = np.random.default_rng(seed)
    extra_idx = rng.choice(len(rest), size=need, replace=False)
    extra = [rest[int(i)] for i in extra_idx]
    eval_users = pinned_eval + extra
    train_users = [uid for uid in rest if uid not in extra][:n_train]
    if len(train_users) < n_train or len(eval_users) < n_eval:
        raise RuntimeError(
            f"need {n_train} train / {n_eval} eval, got "
            f"{len(train_users)} / {len(eval_users)} from {len(ranked)} eligible"
        )
    return train_users, eval_users


def compact_sample(sample: Dict[str, torch.Tensor], width: int) -> Dict[str, torch.Tensor]:
    sample["delta"] = sample["delta"][:width].to(torch.float16)
    sample["age_features"] = sample["age_features"][:width].to(torch.float16)
    sample["candidates"] = sample["candidates"].to(torch.float16)
    if "tokens" in sample:
        sample["tokens"] = sample["tokens"][:width].to(torch.float16)
    return sample


def renamed_catalog_metrics(metrics: Mapping[str, float], k: int) -> Dict[str, float]:
    return {
        f"ndcg{k}": float(metrics["ndcg10"]),
        f"hr{k}": float(metrics["hr10"]),
        "target_rank": float(metrics["target_rank"]),
        f"fidelity_ndcg{k}": float(metrics["fidelity_ndcg10_vs_oracle"]),
        f"top{k}_overlap": float(metrics["top10_overlap_vs_oracle"]),
    }


def capture_embedding_update(model) -> Tuple[torch.Tensor, torch.Tensor] | None:
    weight = model._embedding_module._item_emb.weight
    grad = weight.grad
    if grad is None:
        return None
    changed = torch.nonzero(grad.detach().abs().sum(dim=-1) > 0, as_tuple=False).view(-1)
    if changed.numel() == 0:
        return None
    return (
        changed.detach().cpu().to(torch.int32),
        weight.detach()[changed].half().cpu(),
    )


SparseUpdate = Tuple[int, torch.Tensor, torch.Tensor]


def _reset_item_table(model, optimizer, initial_weight: torch.Tensor) -> None:
    with torch.no_grad():
        model._embedding_module._item_emb.weight.copy_(initial_weight)
    optimizer.state.clear()
    optimizer.zero_grad(set_to_none=True)


def walk_and_collect(
    *,
    model,
    optimizer,
    loss_module,
    sampler,
    anchor: Dict[int, List[Tuple[int, int]]],
    online: Dict[int, List[Tuple[int, int]]],
    user_ids: Sequence[int],
    prefill_len: int,
    max_visits: int,
    max_seq_len: int,
    device: torch.device,
    train: bool,
    collect_for: Sequence[int] | None,
    rank_for: Sequence[int] | None,
    candidate_count: int,
    sampled_rank_count: int,
    ndcg_k: int,
    rng: np.random.Generator,
    log_embedding_updates: bool,
    recency_divisor: float = 3_600_000.0,
    isolated_users: bool = False,
    visit_hook: Callable[..., Dict[str, Any]] | None = None,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, torch.Tensor]],
    List[Dict[str, Any]],
    List[SparseUpdate],
]:
    """Walk clicks, freeze historical KV, optionally train item embeddings.

    Default (isolated_users=False) keeps one shared item table and interleaves
    users by timestamp. That is realistic, but on a small catalog like ML-1M a
    later user's visit 1 already sees a heavily updated table, so frozen-KV
    angle starts large instead of growing from ~0.

    isolated_users=True restores the checkpoint item table for every user, then
    walks that user alone. Visit 1 is then a true zero-drift point; later visits
    accumulate only that user's embedding-only updates.
    """
    dense_before = dense_sha256(model)
    initial_weight = model._embedding_module._item_emb.weight.detach().clone()
    if not isolated_users:
        records, samples, rank_payloads, sparse_log = _walk_group(
            model=model,
            optimizer=optimizer,
            loss_module=loss_module,
            sampler=sampler,
            anchor=anchor,
            online=online,
            user_ids=user_ids,
            prefill_len=prefill_len,
            max_visits=max_visits,
            max_seq_len=max_seq_len,
            device=device,
            train=train,
            collect_for=collect_for,
            rank_for=rank_for,
            candidate_count=candidate_count,
            sampled_rank_count=sampled_rank_count,
            ndcg_k=ndcg_k,
            rng=rng,
            log_embedding_updates=log_embedding_updates,
            recency_divisor=recency_divisor,
            dense_before=dense_before,
            visit_hook=visit_hook,
        )
        _log_visit1_angle(records)
        return records, samples, rank_payloads, sparse_log

    records: List[Dict[str, Any]] = []
    samples: List[Dict[str, torch.Tensor]] = []
    rank_payloads: List[Dict[str, Any]] = []
    sparse_log: List[SparseUpdate] = []
    for index, uid in enumerate(user_ids):
        _reset_item_table(model, optimizer, initial_weight)
        if dense_sha256(model) != dense_before:
            raise RuntimeError("dense parameters moved while restoring item table")
        print(
            f"  isolated user {index + 1}/{len(user_ids)} uid={uid}",
            flush=True,
        )
        rec, samp, rank, sparse = _walk_group(
            model=model,
            optimizer=optimizer,
            loss_module=loss_module,
            sampler=sampler,
            anchor=anchor,
            online=online,
            user_ids=[uid],
            prefill_len=prefill_len,
            max_visits=max_visits,
            max_seq_len=max_seq_len,
            device=device,
            train=train,
            collect_for=collect_for,
            rank_for=rank_for,
            candidate_count=candidate_count,
            sampled_rank_count=sampled_rank_count,
            ndcg_k=ndcg_k,
            rng=rng,
            log_embedding_updates=log_embedding_updates,
            recency_divisor=recency_divisor,
            dense_before=dense_before,
            visit_hook=visit_hook,
        )
        records.extend(rec)
        samples.extend(samp)
        rank_payloads.extend(rank)
        sparse_log.extend(sparse)
    if train and dense_sha256(model) != dense_before:
        raise RuntimeError("dense parameters moved by the end of the walk")
    _log_visit1_angle(records)
    return records, samples, rank_payloads, sparse_log


def _log_visit1_angle(records: Sequence[Mapping[str, Any]]) -> None:
    visit1 = [float(row["angle_deg"]) for row in records if int(row["visit"]) == 1]
    if not visit1:
        return
    print(
        f"  visit1 mean angle={float(np.mean(visit1)):.4f} n={len(visit1)} "
        f"(isolated/lazy-init should be ~0)",
        flush=True,
    )


def _walk_group(
    *,
    model,
    optimizer,
    loss_module,
    sampler,
    anchor: Dict[int, List[Tuple[int, int]]],
    online: Dict[int, List[Tuple[int, int]]],
    user_ids: Sequence[int],
    prefill_len: int,
    max_visits: int,
    max_seq_len: int,
    device: torch.device,
    train: bool,
    collect_for: Sequence[int] | None,
    rank_for: Sequence[int] | None,
    candidate_count: int,
    sampled_rank_count: int,
    ndcg_k: int,
    rng: np.random.Generator,
    log_embedding_updates: bool,
    recency_divisor: float,
    dense_before: str,
    visit_hook: Callable[..., Dict[str, Any]] | None = None,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, torch.Tensor]],
    List[Dict[str, Any]],
    List[SparseUpdate],
]:
    collect_set = set(collect_for or [])
    rank_set = set(rank_for or [])
    width = prefill_len + max_visits
    histories = {uid: list(anchor[uid])[-max_seq_len:] for uid in user_ids}
    streams = {uid: list(online[uid][:max_visits]) for uid in user_ids}
    cursors = {uid: 0 for uid in user_ids}
    states: Dict[int, Any] = {}
    user_sparse_counts = {uid: 0 for uid in user_ids}
    records: List[Dict[str, Any]] = []
    samples: List[Dict[str, torch.Tensor]] = []
    rank_payloads: List[Dict[str, Any]] = []
    sparse_log: List[SparseUpdate] = []
    remaining = sum(len(stream) for stream in streams.values())
    global_step = 0
    while remaining:
        next_uid = min(
            (uid for uid in user_ids if cursors[uid] < len(streams[uid])),
            key=lambda uid: streams[uid][cursors[uid]][1],
        )
        item_id, timestamp = streams[next_uid][cursors[next_uid]]
        cursors[next_uid] += 1
        remaining -= 1
        history = histories[next_uid]
        if next_uid not in states:
            states[next_uid] = initialize_probe(
                model,
                next_uid,
                history[-prefill_len:],
                max_seq_len,
                model._embedding_module._item_emb.weight.detach(),
                device,
            )
        state = states[next_uid]
        visit = int(state.appends) + 1
        seq_len = int(state.length[0])
        embedding_table = model._embedding_module._item_emb.weight.detach()
        oracle = encode_with_embedding_table(
            model,
            state.ids,
            state.length,
            state.timestamps,
            embedding_table,
        )
        stale_angle = angle_deg(state.last_user_embedding, oracle)
        catalog_metrics = None
        sampled_metrics = None
        oracle_catalog = None
        if next_uid in rank_set:
            catalog_metrics = renamed_catalog_metrics(
                evaluate_embedding(
                    state.last_user_embedding,
                    oracle,
                    int(item_id),
                    embedding_table,
                    k=ndcg_k,
                ),
                ndcg_k,
            )
            oracle_catalog = renamed_catalog_metrics(
                evaluate_embedding(
                    oracle,
                    oracle,
                    int(item_id),
                    embedding_table,
                    k=ndcg_k,
                ),
                ndcg_k,
            )
            negatives = sample_without_replacement(
                rng,
                embedding_table.shape[0] - 1,
                int(item_id),
                sampled_rank_count - 1,
            )
            sampled_ids = torch.tensor(
                [int(item_id), *negatives.tolist()], dtype=torch.long
            )
            sampled_emb = embedding_table[sampled_ids.to(embedding_table.device)].float()
            stale_sampled = sampled_target_metrics(
                state.last_user_embedding, sampled_emb, k=ndcg_k
            )
            oracle_sampled = sampled_target_metrics(oracle, sampled_emb, k=ndcg_k)
            sampled_metrics = {
                "stale_sampled_ndcg50": float(stale_sampled[f"sampled_ndcg{ndcg_k}"]),
                "oracle_sampled_ndcg50": float(oracle_sampled[f"sampled_ndcg{ndcg_k}"]),
                "stale_sampled_rank": float(stale_sampled["sampled_target_rank"]),
                "oracle_sampled_rank": float(oracle_sampled["sampled_target_rank"]),
            }
            rank_payloads.append(
                {
                    "user_id": int(next_uid),
                    "visit": visit,
                    "target": int(item_id),
                    "n_sparse_updates": len(sparse_log),
                    "n_user_sparse_updates": int(user_sparse_counts[next_uid]),
                    "sampled_emb": sampled_emb.half().cpu(),
                    "stale_ndcg50": catalog_metrics[f"ndcg{ndcg_k}"],
                    "oracle_ndcg50": oracle_catalog[f"ndcg{ndcg_k}"],
                    "stale_hr50": catalog_metrics[f"hr{ndcg_k}"],
                    "oracle_hr50": oracle_catalog[f"hr{ndcg_k}"],
                    "stale_rank": catalog_metrics["target_rank"],
                    "oracle_rank": oracle_catalog["target_rank"],
                    "stale_fidelity_ndcg50": catalog_metrics[f"fidelity_ndcg{ndcg_k}"],
                    **sampled_metrics,
                }
            )
        if next_uid in collect_set:
            negatives = sample_without_replacement(
                rng,
                embedding_table.shape[0] - 1,
                int(item_id),
                candidate_count - 1,
            )
            candidate_ids = torch.tensor(
                [int(item_id), *negatives.tolist()], dtype=torch.long
            )
            samples.append(
                compact_sample(
                    make_transition_sample(
                        user_id=state.user_id,
                        interaction_index=visit,
                        timestamp=int(timestamp),
                        ids=state.ids[:, :width],
                        timestamps=state.timestamps[:, :width],
                        length=int(state.length[0]),
                        birth_embeddings=state.birth_embeddings[:width],
                        current_embedding_table=embedding_table,
                        u_stale=state.last_user_embedding,
                        u_oracle=oracle,
                        candidate_ids=candidate_ids,
                        evaluable=True,
                        recency_divisor=recency_divisor,
                    ),
                    width,
                )
            )
        # Optional read-only probe of the pre-append state (default off).
        hook_row: Dict[str, Any] | None = None
        if visit_hook is not None and next_uid in rank_set:
            hook_row = visit_hook(
                model=model,
                state=state,
                embedding_table=embedding_table,
                oracle=oracle,
                item_id=int(item_id),
                visit=visit,
                timestamp=int(timestamp),
            )
        prefix_diff = append_probe(
            model,
            state,
            item_id,
            timestamp,
            model._embedding_module._item_emb.weight.detach(),
            check_immutability=int(state.appends) <= 3,
        )
        if prefix_diff is not None and prefix_diff > 1e-5:
            raise RuntimeError(f"KV prefix mutated: {prefix_diff}")
        loss = None
        example = make_example(next_uid, item_id, history, max_seq_len)
        if train and example is not None:
            loss = train_one_click(
                model,
                optimizer,
                loss_module,
                sampler,
                example,
                max_seq_len,
                device,
            )
            if log_embedding_updates:
                update = capture_embedding_update(model)
                if update is not None:
                    sparse_log.append((int(next_uid), update[0], update[1]))
                    user_sparse_counts[next_uid] += 1
            if global_step < 5 or global_step % 500 == 0:
                if dense_sha256(model) != dense_before:
                    raise RuntimeError("dense parameters moved during visit training")
        history.append((item_id, timestamp))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
        global_step += 1
        record = {
            "mode": "emb_update" if train else "no_update",
            "user_id": int(next_uid),
            "visit": visit,
            "global_step": global_step,
            "timestamp": int(timestamp),
            "item_id": int(item_id),
            "seq_len": seq_len,
            "angle_deg": stale_angle,
            "loss": loss,
        }
        if catalog_metrics is not None and oracle_catalog is not None:
            record["stale_ndcg50"] = catalog_metrics[f"ndcg{ndcg_k}"]
            record["oracle_ndcg50"] = oracle_catalog[f"ndcg{ndcg_k}"]
            record["stale_hr50"] = catalog_metrics[f"hr{ndcg_k}"]
            record["oracle_hr50"] = oracle_catalog[f"hr{ndcg_k}"]
            record["stale_rank"] = catalog_metrics["target_rank"]
            record["oracle_rank"] = oracle_catalog["target_rank"]
            record["stale_fidelity_ndcg50"] = catalog_metrics[f"fidelity_ndcg{ndcg_k}"]
        if sampled_metrics is not None:
            record.update(sampled_metrics)
        if hook_row:
            record.update(hook_row)
        records.append(record)
        if global_step % 200 == 0 or remaining == 0:
            extra = ""
            if catalog_metrics is not None:
                extra = f" ndcg50={catalog_metrics[f'ndcg{ndcg_k}']:.4f}"
            print(
                f"  {'train' if train else 'control'} step={global_step} "
                f"left={remaining} user={next_uid} visit={state.appends} "
                f"angle={stale_angle:.3f} loss={loss if loss is not None else 'na'}"
                f"{extra}",
                flush=True,
            )
    if train and dense_sha256(model) != dense_before:
        raise RuntimeError("dense parameters moved by the end of the walk")
    return records, samples, rank_payloads, sparse_log


@torch.no_grad()
def apply_sidecar(
    sidecar: torch.nn.Module,
    data,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[List[Dict[str, Any]], torch.Tensor]:
    sidecar.eval()
    rows: List[Dict[str, Any]] = []
    corrected_chunks: List[torch.Tensor] = []
    for start in range(0, len(data), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(data)))
        user = data.u_stale[indices].to(device)
        oracle = normalize(data.u_oracle[indices].to(device))
        residual = model_forward(sidecar, data, indices, device)
        corrected = apply_correction(user, residual)
        stale_cos = (normalize(user) * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        corr_cos = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        stale_angle = torch.rad2deg(torch.acos(stale_cos))
        corr_angle = torch.rad2deg(torch.acos(corr_cos))
        residual_norm = residual.float().norm(dim=-1)
        corrected_chunks.append(corrected.detach().cpu())
        for offset, index in enumerate(indices.tolist()):
            rows.append(
                {
                    "user_id": int(data.user_ids[index]),
                    "visit": int(data.interaction_indices[index]),
                    "stale_angle_deg": float(stale_angle[offset]),
                    "sidecar_angle_deg": float(corr_angle[offset]),
                    "residual_l2": float(residual_norm[offset]),
                }
            )
    return rows, torch.cat(corrected_chunks, dim=0)


@torch.no_grad()
def sidecar_ranking(
    *,
    corrected: torch.Tensor,
    eval_data,
    rank_payloads: Sequence[Mapping[str, Any]],
    sparse_log: Sequence[SparseUpdate],
    initial_table: torch.Tensor,
    device: torch.device,
    ndcg_k: int,
    isolated_users: bool = False,
) -> List[Dict[str, Any]]:
    if len(rank_payloads) != len(corrected):
        raise RuntimeError(
            f"rank payloads {len(rank_payloads)} != corrected {len(corrected)}"
        )
    table = initial_table.float().to(device)
    applied = 0
    current_uid: int | None = None
    user_updates: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
    if isolated_users:
        for uid, ids, values in sparse_log:
            user_updates[int(uid)].append((ids, values))
    rows: List[Dict[str, Any]] = []
    for index, payload in enumerate(rank_payloads):
        if isolated_users:
            uid = int(payload["user_id"])
            if uid != current_uid:
                table.copy_(initial_table.float().to(device))
                current_uid = uid
                applied = 0
            need = int(payload["n_user_sparse_updates"])
            updates = user_updates[uid]
            while applied < need:
                ids, values = updates[applied]
                table[ids.to(device=device, dtype=torch.long)] = values.float().to(
                    device
                )
                applied += 1
        else:
            need = int(payload["n_sparse_updates"])
            while applied < need:
                _uid, ids, values = sparse_log[applied]
                table[ids.to(device=device, dtype=torch.long)] = values.float().to(
                    device
                )
                applied += 1
        oracle = eval_data.u_oracle[index]
        metrics = renamed_catalog_metrics(
            evaluate_embedding(
                corrected[index],
                oracle,
                int(payload["target"]),
                table,
                k=ndcg_k,
            ),
            ndcg_k,
        )
        sampled = sampled_target_metrics(
            corrected[index],
            payload["sampled_emb"].float(),
            k=ndcg_k,
        )
        rows.append(
            {
                "sidecar_ndcg50": metrics[f"ndcg{ndcg_k}"],
                "sidecar_hr50": metrics[f"hr{ndcg_k}"],
                "sidecar_rank": metrics["target_rank"],
                "sidecar_fidelity_ndcg50": metrics[f"fidelity_ndcg{ndcg_k}"],
                "sidecar_sampled_ndcg50": float(sampled[f"sampled_ndcg{ndcg_k}"]),
                "sidecar_sampled_rank": float(sampled["sampled_target_rank"]),
            }
        )
        if (index + 1) % 1000 == 0 or index + 1 == len(rank_payloads):
            print(
                f"  sidecar ranking {index + 1}/{len(rank_payloads)} "
                f"ndcg50={rows[-1]['sidecar_ndcg50']:.4f}",
                flush=True,
            )
    return rows


def mean_at(rows: Sequence[Mapping[str, Any]], key: str, visit: int) -> float:
    values = [float(row[key]) for row in rows if int(row["visit"]) == visit]
    return float(np.mean(values)) if values else float("nan")


def _mean_by_visit(rows: Sequence[Mapping[str, Any]], key: str) -> Tuple[List[int], List[float]]:
    by_visit: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        if key not in row or row[key] is None:
            continue
        by_visit[int(row["visit"])].append(float(row[key]))
    xs = sorted(by_visit)
    return xs, [float(np.mean(by_visit[x])) for x in xs]


def plot_eval(
    no_update: Sequence[Mapping[str, Any]],
    sidecar_rows: Sequence[Mapping[str, Any]],
    pinned: Sequence[int],
    split_visit: int,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    xs_c, ys_c = _mean_by_visit(no_update, "angle_deg")
    xs_s, ys_s = _mean_by_visit(sidecar_rows, "stale_angle_deg")
    xs_d, ys_d = _mean_by_visit(sidecar_rows, "sidecar_angle_deg")
    axes[0].plot(xs_c, ys_c, "k--", marker="o", ms=3, label="no-update control")
    axes[0].plot(xs_s, ys_s, "C0-", marker="o", ms=3, label="frozen KV")
    axes[0].plot(xs_d, ys_d, "C1-", marker="o", ms=3, label="attn sidecar")
    axes[0].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[0].set_title("Held-out users: mean raw angle")
    pinned_set = set(pinned)
    for uid in pinned:
        stale = [row for row in sidecar_rows if int(row["user_id"]) == uid]
        if not stale:
            continue
        axes[1].plot(
            [row["visit"] for row in stale],
            [row["stale_angle_deg"] for row in stale],
            color="C0",
            alpha=0.35,
        )
        axes[1].plot(
            [row["visit"] for row in stale],
            [row["sidecar_angle_deg"] for row in stale],
            color="C1",
            alpha=0.85,
            label=f"sidecar u{uid}" if uid == pinned[0] else None,
        )
    if any(int(row["user_id"]) in pinned_set for row in sidecar_rows):
        axes[1].plot([], [], color="C0", alpha=0.35, label="frozen KV")
    axes[1].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[1].set_title("Original 8 users: stale vs sidecar")
    for axis in axes:
        axis.set_xlabel("Visit index after April prefill")
        axis.set_ylabel("Angle to full-recompute user embedding (deg)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_ndcg(
    sidecar_rows: Sequence[Mapping[str, Any]],
    split_visit: int,
    output_path: str,
    xlabel: str = "Visit index after prefill",
    pinned: Sequence[int] | None = None,
) -> None:
    """Oracle-referenced ranking overlap. Oracle self-overlap is 1 and is the ceiling."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    xs_stale, ys_stale = _mean_by_visit(sidecar_rows, "stale_fidelity_ndcg50")
    xs_side, ys_side = _mean_by_visit(sidecar_rows, "sidecar_fidelity_ndcg50")
    axes[0].axhline(1.0, color="0.35", ls="--", lw=1.2, label="oracle")
    axes[0].plot(xs_stale, ys_stale, "C0-", lw=1.6, label="frozen KV")
    axes[0].plot(xs_side, ys_side, "C1-", lw=1.6, label="attn sidecar")
    axes[0].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Mean top-50 overlap with oracle")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Fidelity NDCG@50 vs oracle")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    users = list(pinned) if pinned else sorted({int(row["user_id"]) for row in sidecar_rows})[:8]
    for uid in users:
        user_rows = [row for row in sidecar_rows if int(row["user_id"]) == uid]
        if not user_rows:
            continue
        axes[1].plot(
            [row["visit"] for row in user_rows],
            [row["stale_fidelity_ndcg50"] for row in user_rows],
            color="C0",
            alpha=0.35,
        )
        axes[1].plot(
            [row["visit"] for row in user_rows],
            [row["sidecar_fidelity_ndcg50"] for row in user_rows],
            color="C1",
            alpha=0.85,
            label="sidecar" if uid == users[0] else None,
        )
    axes[1].plot([], [], color="C0", alpha=0.35, label="frozen KV")
    axes[1].axhline(1.0, color="0.35", ls="--", lw=1.2, label="oracle")
    axes[1].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Per-user top-50 overlap with oracle")
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("Fidelity NDCG@50 vs oracle")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--manifest",
        default="results/kuairand_stale_kv/anchor_l1024_seed20260814/temporal_manifest.json",
    )
    result.add_argument(
        "--checkpoint",
        default="results/kuairand_stale_kv/anchor_l1024_seed20260814/checkpoint_best.pt",
    )
    result.add_argument("--anchor-log", default=DEFAULT_ANCHOR_LOG)
    result.add_argument("--online-log", default=DEFAULT_ONLINE_LOG)
    result.add_argument(
        "--output-dir",
        default="results/kuairand_embedding_only_kv/visit_angle_sidecar_u300",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--n-train-users", type=int, default=300)
    result.add_argument("--n-eval-users", type=int, default=50)
    result.add_argument("--prefill-len", type=int, default=128)
    result.add_argument("--max-visits", type=int, default=200)
    result.add_argument("--train-visit-end", type=int, default=160)
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=512)
    result.add_argument("--candidate-count", type=int, default=32)
    result.add_argument("--sampled-rank-count", type=int, default=1000)
    result.add_argument("--ndcg-k", type=int, default=50)
    result.add_argument("--sidecar-hidden", type=int, default=64)
    result.add_argument("--sidecar-epochs", type=int, default=40)
    result.add_argument("--sidecar-lr", type=float, default=1e-3)
    result.add_argument("--sidecar-batch-size", type=int, default=64)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument(
        "--isolated-users",
        action="store_true",
        help="Reset the item table for each user so visit-1 angle starts at ~0",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item2id, meta = load_manifest(args.manifest)
    max_seq_len = int(meta["max_seq_len"])
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    print("loading clicks", flush=True)
    anchor = mapped_clicks(load_positive_clicks(args.anchor_log), item2id)
    online = mapped_clicks(load_positive_clicks(args.online_log), item2id)
    ranked = select_users(
        anchor,
        online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        n_users=args.n_train_users + args.n_eval_users,
    )
    train_users, eval_users = split_users(
        ranked,
        n_train=args.n_train_users,
        n_eval=args.n_eval_users,
        seed=args.seed,
        pinned=PINNED_EVAL_USERS,
    )
    walk_users = train_users + eval_users
    print(
        f"eligible_used={len(walk_users)} train={len(train_users)} "
        f"eval={len(eval_users)} pinned={[u for u in PINNED_EVAL_USERS if u in eval_users]}",
        flush=True,
    )

    walk_kwargs = dict(
        anchor=anchor,
        online=online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        max_seq_len=max_seq_len,
        device=device,
        candidate_count=args.candidate_count,
        sampled_rank_count=args.sampled_rank_count,
        ndcg_k=args.ndcg_k,
    )

    print("=== no-update control on eval users ===", flush=True)
    model, optimizer, loss_module, sampler = build_trainables(
        args, int(meta["num_items"]), max_seq_len, device
    )
    control_records, _, control_rank, _ = walk_and_collect(
        model=model,
        optimizer=optimizer,
        loss_module=loss_module,
        sampler=sampler,
        user_ids=eval_users,
        train=False,
        collect_for=(),
        rank_for=eval_users,
        rng=np.random.default_rng(args.seed),
        log_embedding_updates=False,
        isolated_users=args.isolated_users,
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("=== embedding update on train+eval users ===", flush=True)
    model, optimizer, loss_module, sampler = build_trainables(
        args, int(meta["num_items"]), max_seq_len, device
    )
    initial_table = model._embedding_module._item_emb.weight.detach().half().cpu().clone()
    train_records, all_samples, eval_rank, sparse_log = walk_and_collect(
        model=model,
        optimizer=optimizer,
        loss_module=loss_module,
        sampler=sampler,
        user_ids=walk_users,
        train=True,
        collect_for=walk_users,
        rank_for=eval_users,
        rng=np.random.default_rng(args.seed + 1),
        log_embedding_updates=True,
        isolated_users=args.isolated_users,
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_set = set(train_users)
    eval_set = set(eval_users)
    train_samples = [row for row in all_samples if int(row["user_id"]) in train_set]
    eval_samples = [row for row in all_samples if int(row["user_id"]) in eval_set]
    del all_samples
    if len(eval_samples) != len(eval_rank):
        raise RuntimeError(
            f"eval samples {len(eval_samples)} != rank payloads {len(eval_rank)}"
        )
    train_data = stack_transition_samples(train_samples)
    eval_data = stack_transition_samples(eval_samples)
    del train_samples, eval_samples

    train_idx = torch.where(train_data.interaction_indices <= args.train_visit_end)[0]
    val_idx = torch.where(train_data.interaction_indices > args.train_visit_end)[0]
    print(
        f"training attention sidecar n_train={int(train_idx.numel())} "
        f"n_val={int(val_idx.numel())} n_eval={len(eval_data)} "
        f"sparse_updates={len(sparse_log)}",
        flush=True,
    )
    sidecar = RecencyDeltaAttention(
        dim=int(train_data.u_stale.shape[-1]),
        hidden=args.sidecar_hidden,
        use_recency=True,
    )
    sidecar, sidecar_report = train_sidecar(
        sidecar,
        train_data,
        train_idx,
        val_idx,
        device,
        epochs=args.sidecar_epochs,
        batch_size=args.sidecar_batch_size,
        lr=args.sidecar_lr,
    )
    del train_data
    sidecar_rows, corrected = apply_sidecar(sidecar, eval_data, device)
    print("=== sidecar NDCG@50 on held-out users ===", flush=True)
    ranking_rows = sidecar_ranking(
        corrected=corrected,
        eval_data=eval_data,
        rank_payloads=eval_rank,
        sparse_log=sparse_log,
        initial_table=initial_table,
        device=device,
        ndcg_k=args.ndcg_k,
        isolated_users=args.isolated_users,
    )
    for row, payload, ranking in zip(sidecar_rows, eval_rank, ranking_rows):
        if int(row["user_id"]) != int(payload["user_id"]) or int(row["visit"]) != int(
            payload["visit"]
        ):
            raise RuntimeError("eval sidecar rows are not aligned with rank payloads")
        row.update(
            {
                "stale_ndcg50": payload["stale_ndcg50"],
                "oracle_ndcg50": payload["oracle_ndcg50"],
                "stale_sampled_ndcg50": payload["stale_sampled_ndcg50"],
                "oracle_sampled_ndcg50": payload["oracle_sampled_ndcg50"],
                "stale_fidelity_ndcg50": payload["stale_fidelity_ndcg50"],
                "stale_rank": payload["stale_rank"],
                "oracle_rank": payload["oracle_rank"],
                **ranking,
            }
        )
    torch.save(
        {
            "state_dict": sidecar.state_dict(),
            "hidden": args.sidecar_hidden,
            "dim": int(eval_data.u_stale.shape[-1]),
        },
        os.path.join(args.output_dir, "attention_sidecar.pt"),
    )

    plot_path = os.path.join(args.output_dir, "visit_angle_sidecar.png")
    ndcg_plot_path = os.path.join(args.output_dir, "visit_ndcg50_sidecar.png")
    plot_eval(
        control_records,
        sidecar_rows,
        PINNED_EVAL_USERS,
        args.train_visit_end,
        plot_path,
    )
    plot_ndcg(sidecar_rows, args.train_visit_end, ndcg_plot_path)
    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in control_records:
            handle.write(json.dumps(row) + "\n")
        for row in train_records:
            handle.write(json.dumps(row) + "\n")
        for row in sidecar_rows:
            handle.write(json.dumps({"mode": "sidecar_eval", **row}) + "\n")

    last = args.max_visits
    eval_stale_last = [
        row["stale_angle_deg"] for row in sidecar_rows if int(row["visit"]) == last
    ]
    eval_side_last = [
        row["sidecar_angle_deg"] for row in sidecar_rows if int(row["visit"]) == last
    ]
    reduced = [
        row
        for row in sidecar_rows
        if row["sidecar_angle_deg"] < row["stale_angle_deg"]
    ]
    ndcg_improved = [
        row
        for row in sidecar_rows
        if row["sidecar_ndcg50"] > row["stale_ndcg50"]
    ]
    sampled_improved = [
        row
        for row in sidecar_rows
        if row["sidecar_sampled_ndcg50"] > row["stale_sampled_ndcg50"]
    ]
    summary = {
        "train_users": train_users,
        "eval_users": eval_users,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": args.max_visits,
        "train_visit_end": args.train_visit_end,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "protocol": {
            "trainer_updates_dense": False,
            "weight_decay": 0.0,
            "shared_item_table": not args.isolated_users,
            "isolated_users": bool(args.isolated_users),
            "sidecar": "RecencyDeltaAttention",
            "eval_users_held_out_from_sidecar": True,
            "angle": "raw_no_baseline_subtraction",
            "ranking": "next_click_before_append",
            "ndcg_k": args.ndcg_k,
            "sampled_rank_count": args.sampled_rank_count,
        },
        "sidecar_report": sidecar_report,
        "no_update_eval_angle_visit1": mean_at(control_records, "angle_deg", 1),
        "stale_eval_angle_visit1": mean_at(sidecar_rows, "stale_angle_deg", 1),
        "no_update_eval_angle_last": mean_at(control_records, "angle_deg", last),
        "stale_eval_angle_last": float(np.mean(eval_stale_last)),
        "sidecar_eval_angle_last": float(np.mean(eval_side_last)),
        "eval_fraction_angle_reduced": float(len(reduced) / max(len(sidecar_rows), 1)),
        "eval_mean_residual_l2": float(
            np.mean([row["residual_l2"] for row in sidecar_rows])
        ),
        "no_update_eval_ndcg50_last": mean_at(control_records, "stale_ndcg50", last),
        "stale_eval_ndcg50_last": mean_at(sidecar_rows, "stale_ndcg50", last),
        "sidecar_eval_ndcg50_last": mean_at(sidecar_rows, "sidecar_ndcg50", last),
        "oracle_eval_ndcg50_last": mean_at(sidecar_rows, "oracle_ndcg50", last),
        "stale_eval_sampled_ndcg50_last": mean_at(
            sidecar_rows, "stale_sampled_ndcg50", last
        ),
        "sidecar_eval_sampled_ndcg50_last": mean_at(
            sidecar_rows, "sidecar_sampled_ndcg50", last
        ),
        "oracle_eval_sampled_ndcg50_last": mean_at(
            sidecar_rows, "oracle_sampled_ndcg50", last
        ),
        "stale_eval_fidelity_ndcg50_last": mean_at(
            sidecar_rows, "stale_fidelity_ndcg50", last
        ),
        "sidecar_eval_fidelity_ndcg50_last": mean_at(
            sidecar_rows, "sidecar_fidelity_ndcg50", last
        ),
        "eval_fraction_ndcg50_improved": float(
            len(ndcg_improved) / max(len(sidecar_rows), 1)
        ),
        "eval_fraction_sampled_ndcg50_improved": float(
            len(sampled_improved) / max(len(sidecar_rows), 1)
        ),
        "plot": os.path.abspath(plot_path),
        "ndcg_plot": os.path.abspath(ndcg_plot_path),
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
