#!/usr/bin/env python3
"""MovieLens-1M embedding-only frozen-KV + attention sidecar.

Default protocol isolates each user: freeze dense, restore the checkpoint item
table, prefill KV, then walk that user's later clicks one at a time. Each click
updates only item embeddings. Frozen-KV user vectors are compared with a full
recompute on the current table; angle should start near 0 and grow. Use
--shared-item-table for the old 350-user interleaved catalog.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from typing import Dict, List, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import pandas as pd
import torch

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

from data import sha256_file  # noqa: E402
from modeling import (  # noqa: E402
    build_hstu,
    freeze_dense_train_embeddings,
    split_trainer_parameters,
)
from run_ml1m_true_kv_stationary import (  # noqa: E402
    DEFAULT_CKPT,
    ML1M_MAX_ITEM_ID,
    safe_load_checkpoint_ml1m,
)
from run_visit_angle import json_dump, select_users  # noqa: E402
from run_visit_angle_sidecar import (  # noqa: E402
    apply_sidecar,
    mean_at,
    plot_eval,
    plot_ndcg,
    sidecar_ranking,
    split_users,
    walk_and_collect,
)
from sidecar import RecencyDeltaAttention, stack_transition_samples, train_sidecar  # noqa: E402


DEFAULT_SEQ_CSV = os.path.join(REPO_ROOT, "tmp/ml-1m/sasrec_format.csv")


def _parse_int_list(value) -> List[int]:
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        return [int(v) for v in ast.literal_eval(text)]
    return [int(v) for v in text.split(",") if v != ""]


def load_ml1m_prefix_suffix(
    seq_csv: str,
    *,
    prefill_len: int,
    max_item_id: int,
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]]]:
    print(f"loading ml-1m sequences from {seq_csv}", flush=True)
    frame = pd.read_csv(seq_csv)
    anchor: Dict[int, List[Tuple[int, int]]] = {}
    online: Dict[int, List[Tuple[int, int]]] = {}
    for row in frame.itertuples(index=False):
        ids = _parse_int_list(row.sequence_item_ids)
        timestamps = _parse_int_list(row.sequence_timestamps)
        if len(ids) != len(timestamps):
            raise RuntimeError(f"user {row.user_id}: ids/ts length mismatch")
        pairs = [
            (int(item_id), int(timestamp))
            for item_id, timestamp in zip(ids, timestamps)
            if 1 <= int(item_id) <= max_item_id
        ]
        if len(pairs) <= prefill_len:
            continue
        uid = int(row.user_id)
        anchor[uid] = pairs[:prefill_len]
        online[uid] = pairs[prefill_len:]
    print(
        f"ml-1m users with prefix+suffix: {len(online)} "
        f"(prefill={prefill_len})",
        flush=True,
    )
    return anchor, online


def build_ml1m_trainables(args, num_items: int, max_seq_len: int, device: torch.device):
    model = build_hstu(
        num_items=num_items,
        max_seq=max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    safe_load_checkpoint_ml1m(model, args.checkpoint, device)
    freeze_dense_train_embeddings(model)
    embeddings, _dense = split_trainer_parameters(model)
    optimizer = torch.optim.AdamW(embeddings, lr=args.emb_lr, weight_decay=0.0)
    loss_module = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=0.05,
        model=model,
    ).to(device)
    sampler = LocalNegativesSampler(
        num_items=num_items,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    return model, optimizer, loss_module, sampler


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--seq-csv", default=DEFAULT_SEQ_CSV)
    result.add_argument("--checkpoint", default=DEFAULT_CKPT)
    result.add_argument(
        "--output-dir",
        default="results/ml1m_embedding_only_kv/visit_angle_sidecar_u300_e50_v80",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--n-train-users", type=int, default=300)
    result.add_argument("--n-eval-users", type=int, default=50)
    result.add_argument("--prefill-len", type=int, default=64)
    result.add_argument("--max-visits", type=int, default=80)
    result.add_argument("--max-seq-len", type=int, default=200)
    result.add_argument("--train-visit-end", type=int, default=64)
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=128)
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
    result.add_argument("--max-item-id", type=int, default=ML1M_MAX_ITEM_ID)
    result.add_argument(
        "--isolated-users",
        dest="isolated_users",
        action="store_true",
        default=True,
        help="Reset item table per user so visit-1 frozen-KV angle starts at ~0",
    )
    result.add_argument(
        "--shared-item-table",
        dest="isolated_users",
        action="store_false",
        help="Old protocol: one shared table, users interleaved by timestamp",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    max_seq_len = int(args.max_seq_len)
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    anchor, online = load_ml1m_prefix_suffix(
        args.seq_csv,
        prefill_len=args.prefill_len,
        max_item_id=args.max_item_id,
    )
    ranked = select_users(
        anchor,
        online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        n_users=args.n_train_users + args.n_eval_users,
    )
    pinned = ranked[:8]
    train_users, eval_users = split_users(
        ranked,
        n_train=args.n_train_users,
        n_eval=args.n_eval_users,
        seed=args.seed,
        pinned=pinned,
    )
    walk_users = train_users + eval_users
    print(
        f"ml1m eligible_used={len(walk_users)} train={len(train_users)} "
        f"eval={len(eval_users)} pinned={pinned}",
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
        recency_divisor=3600.0,
        isolated_users=args.isolated_users,
    )
    num_items = int(args.max_item_id)
    print(
        f"ml1m isolated_users={args.isolated_users} "
        f"(visit-1 frozen-KV angle should be ~0 if True)",
        flush=True,
    )

    print("=== no-update control on eval users ===", flush=True)
    model, optimizer, loss_module, sampler = build_ml1m_trainables(
        args, num_items, max_seq_len, device
    )
    control_records, _, _control_rank, _ = walk_and_collect(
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
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("=== embedding update on train+eval users ===", flush=True)
    model, optimizer, loss_module, sampler = build_ml1m_trainables(
        args, num_items, max_seq_len, device
    )
    initial_table = (
        model._embedding_module._item_emb.weight.detach().half().cpu().clone()
    )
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
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_set = set(train_users)
    train_samples = [row for row in all_samples if int(row["user_id"]) in train_set]
    eval_samples = [row for row in all_samples if int(row["user_id"]) in set(eval_users)]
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
        pinned,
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
    summary = {
        "dataset": "ml-1m",
        "train_users": train_users,
        "eval_users": eval_users,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "max_seq_len": max_seq_len,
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
            "timestamps": "unix_seconds",
            "sidecar_recency_divisor": 3600.0,
            "ranking": "next_click_before_append",
            "ndcg_k": args.ndcg_k,
            "sampled_rank_count": args.sampled_rank_count,
            "catalog_size": num_items,
        },
        "sidecar_report": sidecar_report,
        "no_update_eval_angle_visit1": mean_at(control_records, "angle_deg", 1),
        "stale_eval_angle_visit1": mean_at(sidecar_rows, "stale_angle_deg", 1),
        "no_update_eval_angle_last": mean_at(control_records, "angle_deg", last),
        "stale_eval_angle_last": mean_at(sidecar_rows, "stale_angle_deg", last),
        "sidecar_eval_angle_last": mean_at(sidecar_rows, "sidecar_angle_deg", last),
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
        "plot": os.path.abspath(plot_path),
        "ndcg_plot": os.path.abspath(ndcg_plot_path),
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
