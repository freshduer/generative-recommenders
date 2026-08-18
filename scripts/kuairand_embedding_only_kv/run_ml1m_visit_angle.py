#!/usr/bin/env python3
"""MovieLens-1M frozen-KV smoke: official unix seconds, next-click NDCG.

No sidecar. Walk a few users with a frozen item table (control) and again
with embedding-only updates. Angle and NDCG@50 are measured on the prefix
*before* appending the target click, so they use the same user vector.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence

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

from data import sha256_file  # noqa: E402
from run_ml1m_true_kv_stationary import DEFAULT_CKPT, ML1M_MAX_ITEM_ID  # noqa: E402
from run_ml1m_visit_angle_sidecar import (  # noqa: E402
    build_ml1m_trainables,
    load_ml1m_prefix_suffix,
)
from run_visit_angle import json_dump, select_users  # noqa: E402
from run_visit_angle_sidecar import mean_at, walk_and_collect  # noqa: E402


def _mean_by_visit(
    rows: Sequence[Mapping[str, Any]], key: str
) -> tuple[List[int], List[float]]:
    by_visit: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        if key not in row or row[key] is None:
            continue
        by_visit[int(row["visit"])].append(float(row[key]))
    xs = sorted(by_visit)
    return xs, [float(np.mean(by_visit[x])) for x in xs]


def plot_angle(records: Sequence[Mapping[str, Any]], output_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for mode, label, style in (
        ("no_update", "no-update control", "k--"),
        ("emb_update", "frozen KV + emb update", "C0-"),
    ):
        rows = [row for row in records if row["mode"] == mode]
        if not rows:
            continue
        xs, means = _mean_by_visit(rows, "angle_deg")
        axes[0].plot(xs, means, style, marker="o", ms=3, label=label)
        users = sorted({int(row["user_id"]) for row in rows})
        for uid in users:
            user_rows = [row for row in rows if int(row["user_id"]) == uid]
            axes[1].plot(
                [row["visit"] for row in user_rows],
                [row["angle_deg"] for row in user_rows],
                color="C0" if mode == "emb_update" else "k",
                alpha=0.75 if mode == "emb_update" else 0.45,
                ls="-" if mode == "emb_update" else "--",
            )
    axes[0].set_title("Mean raw angle vs visit")
    axes[1].set_title("Per-user raw angle vs visit")
    axes[0].set_xlabel("Visit index after prefix prefill")
    axes[0].set_ylabel("Angle to full-recompute user embedding (deg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Visit index after prefix prefill")
    axes[1].set_ylabel("Angle to full-recompute user embedding (deg)")
    axes[1].grid(True, alpha=0.3)
    axes[1].plot([], [], "k--", label="no-update")
    axes[1].plot([], [], "C0-", label="emb-update")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_fidelity(records: Sequence[Mapping[str, Any]], output_path: str) -> None:
    """Oracle top-50 overlap. Oracle self-overlap is 1 and is the ceiling."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    axes[0].axhline(1.0, color="0.35", ls="--", lw=1.2, label="oracle")
    for mode, label, style in (
        ("no_update", "no-update control", "k--"),
        ("emb_update", "frozen KV + emb update", "C0-"),
    ):
        rows = [row for row in records if row["mode"] == mode]
        if not rows:
            continue
        xs, means = _mean_by_visit(rows, "stale_fidelity_ndcg50")
        axes[0].plot(xs, means, style, marker="o", ms=3, label=label)
        users = sorted({int(row["user_id"]) for row in rows})
        for uid in users:
            user_rows = [row for row in rows if int(row["user_id"]) == uid]
            axes[1].plot(
                [row["visit"] for row in user_rows],
                [float(row["stale_fidelity_ndcg50"]) for row in user_rows],
                color="C0" if mode == "emb_update" else "k",
                alpha=0.75 if mode == "emb_update" else 0.45,
                ls="-" if mode == "emb_update" else "--",
            )
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Mean top-50 overlap with oracle")
    axes[1].set_title("Per-user top-50 overlap with oracle")
    axes[0].set_xlabel("Visit index after prefix prefill")
    axes[0].set_ylabel("Fidelity NDCG@50 vs oracle")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xlabel("Visit index after prefix prefill")
    axes[1].set_ylabel("Fidelity NDCG@50 vs oracle")
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(1.0, color="0.35", ls="--", lw=1.2, label="oracle")
    axes[1].plot([], [], "k--", label="no-update")
    axes[1].plot([], [], "C0-", label="emb-update")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--seq-csv",
        default=os.path.join(REPO_ROOT, "tmp/ml-1m/sasrec_format.csv"),
    )
    result.add_argument(
        "--output-dir",
        default="results/ml1m_embedding_only_kv/visit_angle_u8_v80",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--n-users", type=int, default=8)
    result.add_argument("--prefill-len", type=int, default=64)
    result.add_argument("--max-visits", type=int, default=80)
    result.add_argument("--max-seq-len", type=int, default=200)
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=128)
    result.add_argument("--sampled-rank-count", type=int, default=1000)
    result.add_argument("--ndcg-k", type=int, default=50)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument("--max-item-id", type=int, default=ML1M_MAX_ITEM_ID)
    result.add_argument("--checkpoint", default=DEFAULT_CKPT)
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
    user_ids = select_users(
        anchor,
        online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        n_users=args.n_users,
    )
    print(f"ml1m users={user_ids}", flush=True)

    walk_kwargs = dict(
        anchor=anchor,
        online=online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        max_seq_len=max_seq_len,
        device=device,
        candidate_count=32,
        sampled_rank_count=args.sampled_rank_count,
        ndcg_k=args.ndcg_k,
        recency_divisor=3600.0,
        isolated_users=args.isolated_users,
    )
    num_items = int(args.max_item_id)
    print(
        f"ml1m isolated_users={args.isolated_users} "
        f"(visit-1 angle should be ~0 if True)",
        flush=True,
    )

    print("=== no-update control ===", flush=True)
    model, optimizer, loss_module, sampler = build_ml1m_trainables(
        args, num_items, max_seq_len, device
    )
    control_records, _, _, _ = walk_and_collect(
        model=model,
        optimizer=optimizer,
        loss_module=loss_module,
        sampler=sampler,
        user_ids=user_ids,
        train=False,
        collect_for=(),
        rank_for=user_ids,
        rng=np.random.default_rng(args.seed),
        log_embedding_updates=False,
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("=== embedding-only update ===", flush=True)
    model, optimizer, loss_module, sampler = build_ml1m_trainables(
        args, num_items, max_seq_len, device
    )
    train_records, _, _, _ = walk_and_collect(
        model=model,
        optimizer=optimizer,
        loss_module=loss_module,
        sampler=sampler,
        user_ids=user_ids,
        train=True,
        collect_for=(),
        rank_for=user_ids,
        rng=np.random.default_rng(args.seed + 1),
        log_embedding_updates=False,
        **walk_kwargs,
    )
    del model, optimizer, loss_module, sampler

    records = control_records + train_records
    plot_path = os.path.join(args.output_dir, "visit_angle.png")
    ndcg_path = os.path.join(args.output_dir, "visit_ndcg50.png")
    plot_angle(records, plot_path)
    plot_fidelity(records, ndcg_path)
    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")

    last = args.max_visits
    summary = {
        "dataset": "ml-1m",
        "users": user_ids,
        "n_users": len(user_ids),
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "max_seq_len": max_seq_len,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "protocol": {
            "trainer_updates_dense": False,
            "weight_decay": 0.0,
            "shared_item_table": not args.isolated_users,
            "isolated_users": bool(args.isolated_users),
            "angle": "raw_no_baseline_subtraction",
            "timestamps": "unix_seconds",
            "ranking": "next_click_before_append",
            "sidecar": None,
        },
        "no_update_angle_visit1": mean_at(control_records, "angle_deg", 1),
        "no_update_angle_last": mean_at(control_records, "angle_deg", last),
        "emb_update_angle_visit1": mean_at(train_records, "angle_deg", 1),
        "emb_update_angle_last": mean_at(train_records, "angle_deg", last),
        "no_update_fidelity_ndcg50_last": mean_at(
            control_records, "stale_fidelity_ndcg50", last
        ),
        "emb_update_fidelity_ndcg50_last": mean_at(
            train_records, "stale_fidelity_ndcg50", last
        ),
        "no_update_ndcg50_last": mean_at(control_records, "stale_ndcg50", last),
        "emb_update_ndcg50_last": mean_at(train_records, "stale_ndcg50", last),
        "no_update_oracle_ndcg50_last": mean_at(control_records, "oracle_ndcg50", last),
        "emb_update_oracle_ndcg50_last": mean_at(train_records, "oracle_ndcg50", last),
        "plot": os.path.abspath(plot_path),
        "ndcg_plot": os.path.abspath(ndcg_path),
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
