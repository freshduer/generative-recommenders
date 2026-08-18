#!/usr/bin/env python3
"""Train sidecar v2 on an embedding-only frozen-KV walk.

v2 changes vs RecencyDeltaAttention:
  - 4-head / 2-query attention over [delta, current item embedding]
  - log||delta|| as an extra age feature
  - residual L2 clip
  - no residual-norm penalty; extra acos angle loss
  - train sampling overweights high-angle and late visits
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
from run_seqcsv_visit_angle_sidecar import (  # noqa: E402
    apply_dataset_defaults,
    build_trainables,
    load_last_window,
    load_setup,
    parser as base_parser,
)
from run_visit_angle import json_dump, select_users  # noqa: E402
from run_visit_angle_sidecar import (  # noqa: E402
    mean_at,
    sidecar_ranking,
    split_users,
    walk_and_collect,
)
from sidecar import (  # noqa: E402
    TransitionBatch,
    stack_transition_samples,
)
from sidecar_v2 import (  # noqa: E402
    RecencyDeltaAttentionV2,
    apply_sidecar_v2,
    attach_tokens,
    train_sidecar_v2,
)

SIDECAR_PLOT_STYLE = {
    "oracle": {"color": "#1f77b4", "marker": "*", "label": "full recompute"},
    "no_update": {"color": "#7f7f7f", "marker": "X", "label": "no item update"},
    "frozen_kv": {"color": "#ff7f0e", "marker": "o", "label": "frozen KV"},
    "sidecar_v2": {"color": "#e377c2", "marker": "D", "label": "sidecar v2"},
}


def _batch_to_cache(batch: TransitionBatch) -> Dict[str, Any]:
    payload = batch.to_dict()
    payload["tokens"] = getattr(batch, "tokens", None)
    return payload


def _batch_from_cache(payload: Mapping[str, Any]) -> TransitionBatch:
    batch = TransitionBatch.from_dict(
        {field: payload[field] for field in TransitionBatch.__dataclass_fields__}
    )
    batch.tokens = payload.get("tokens")
    return batch


def save_walk_cache(path: str, payload: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(dict(payload), path)
    print(f"saved walk cache {path}", flush=True)


def load_walk_cache(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    print(f"loading walk cache {path}", flush=True)
    return torch.load(path, map_location="cpu", weights_only=False)


def _mean_by_visit(rows: Sequence[Mapping[str, Any]], key: str) -> Tuple[List[int], List[float]]:
    by_visit: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        if key not in row or row[key] is None:
            continue
        by_visit[int(row["visit"])].append(float(row[key]))
    xs = sorted(by_visit)
    return xs, [float(np.mean(by_visit[x])) for x in xs]


def plot_compare(
    control: Sequence[Mapping[str, Any]],
    v2_rows: Sequence[Mapping[str, Any]],
    split_visit: int,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    xs_c, ys_c = _mean_by_visit(control, "angle_deg")
    xs_s, ys_s = _mean_by_visit(v2_rows, "stale_angle_deg")
    xs_v2, ys_v2 = _mean_by_visit(v2_rows, "sidecar_angle_deg")
    for key, xs, ys, linestyle in (
        ("no_update", xs_c, ys_c, "--"),
        ("frozen_kv", xs_s, ys_s, "-"),
        ("sidecar_v2", xs_v2, ys_v2, "-"),
    ):
        style = SIDECAR_PLOT_STYLE[key]
        axes[0].plot(
            xs,
            ys,
            color=style["color"],
            linestyle=linestyle,
            marker=style["marker"],
            markevery=20,
            ms=4,
            lw=1.6,
            label=style["label"],
        )
    axes[0].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[0].set_title("Held-out users: mean raw angle")

    xs_f1, ys_f1 = _mean_by_visit(v2_rows, "stale_fidelity_ndcg50")
    xs_fv2, ys_fv2 = _mean_by_visit(v2_rows, "sidecar_fidelity_ndcg50")
    oracle_style = SIDECAR_PLOT_STYLE["oracle"]
    axes[1].axhline(
        1.0,
        color=oracle_style["color"],
        ls="--",
        lw=1.2,
        label=oracle_style["label"],
    )
    for key, xs, ys in (
        ("frozen_kv", xs_f1, ys_f1),
        ("sidecar_v2", xs_fv2, ys_fv2),
    ):
        style = SIDECAR_PLOT_STYLE[key]
        axes[1].plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            markevery=20,
            ms=4,
            lw=1.6,
            label=style["label"],
        )
    axes[1].axvline(split_visit, color="gray", ls=":", lw=1)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Mean top-50 overlap with oracle")
    for axis in axes:
        axis.set_xlabel("Visit index after prefill")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("Angle to full-recompute user embedding (deg)")
    axes[1].set_ylabel("Fidelity NDCG@50 vs oracle")
    fig.suptitle("Sidecar correction · offline oracle evaluation", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def merge_ranking(
    rows: List[Dict[str, Any]],
    eval_rank: Sequence[Mapping[str, Any]],
    ranking_rows: Sequence[Mapping[str, Any]],
) -> None:
    for row, payload, ranking in zip(rows, eval_rank, ranking_rows):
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


def last_visit_metrics(rows: Sequence[Mapping[str, Any]], last: int) -> Dict[str, float]:
    return {
        "stale_angle": mean_at(rows, "stale_angle_deg", last),
        "sidecar_angle": mean_at(rows, "sidecar_angle_deg", last),
        "stale_ndcg50": mean_at(rows, "stale_ndcg50", last),
        "sidecar_ndcg50": mean_at(rows, "sidecar_ndcg50", last),
        "oracle_ndcg50": mean_at(rows, "oracle_ndcg50", last),
        "stale_sampled_ndcg50": mean_at(rows, "stale_sampled_ndcg50", last),
        "sidecar_sampled_ndcg50": mean_at(rows, "sidecar_sampled_ndcg50", last),
        "oracle_sampled_ndcg50": mean_at(rows, "oracle_sampled_ndcg50", last),
    }


def parser() -> argparse.ArgumentParser:
    result = base_parser()
    result.add_argument("--sidecar-v2-hidden", type=int, default=128)
    result.add_argument("--sidecar-v2-heads", type=int, default=4)
    result.add_argument("--sidecar-v2-epochs", type=int, default=50)
    result.add_argument("--sidecar-v2-lr", type=float, default=8e-4)
    result.add_argument(
        "--cache-path",
        default="",
        help="Where to write/read the walk tensors. Empty = <output-dir>/walk_cache.pt",
    )
    result.add_argument(
        "--from-cache",
        default="",
        help="Skip the embedding walk and train sidecars from this cache.pt",
    )
    result.add_argument(
        "--walk-only",
        action="store_true",
        help="Save walk_cache.pt and exit without training sidecars.",
    )
    return result


def apply_v2_defaults(args: argparse.Namespace) -> None:
    apply_dataset_defaults(args)
    default_v1 = (
        f"results/{args.dataset}_embedding_only_kv/"
        f"visit_angle_sidecar_u{args.n_train_users}_e{args.n_eval_users}_"
        f"v{args.max_visits}_shared"
    )
    if args.output_dir == default_v1 or args.output_dir.endswith("_shared"):
        if "sidecar_v2" not in args.output_dir:
            args.output_dir = (
                f"results/{args.dataset}_embedding_only_kv/"
                f"visit_angle_sidecar_v2_u{args.n_train_users}_e{args.n_eval_users}_"
                f"v{args.max_visits}_shared"
            )


def main() -> None:
    args = parser().parse_args()
    apply_v2_defaults(args)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    max_seq_len = int(args.max_seq_len)
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    item2id, num_items, setup_users, setup_args = load_setup(args.setup_json)
    cache_path = args.cache_path or os.path.join(args.output_dir, "walk_cache.pt")
    from_cache = args.from_cache or ""

    if from_cache:
        cache = load_walk_cache(from_cache)
        train_users = [int(x) for x in cache["train_users"]]
        eval_users = [int(x) for x in cache["eval_users"]]
        pinned = [int(x) for x in cache["pinned"]]
        control_records = cache["control_records"]
        train_records = cache["train_records"]
        eval_rank = cache["eval_rank"]
        sparse_log = cache["sparse_log"]
        initial_table = cache["initial_table"]
        train_data = _batch_from_cache(cache["train_data"])
        eval_data = _batch_from_cache(cache["eval_data"])
        print(
            f"{args.dataset} loaded cache train={len(train_users)} "
            f"eval={len(eval_users)} n_train={len(train_data)} n_eval={len(eval_data)}",
            flush=True,
        )
    else:
        restrict = setup_users if args.restrict_to_setup_users else None
        if args.restrict_to_setup_users and not setup_users:
            raise RuntimeError(f"{args.setup_json} has no user_ids")
        anchor, online = load_last_window(
            args.seq_csv,
            item2id,
            prefill_len=args.prefill_len,
            max_visits=args.max_visits,
            restrict_users=restrict,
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
            f"{args.dataset} v2-compare eligible_used={len(walk_users)} "
            f"train={len(train_users)} eval={len(eval_users)} pinned={pinned} "
            f"num_items={num_items} max_seq_len={max_seq_len}",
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
            recency_divisor=float(args.recency_divisor),
            isolated_users=args.isolated_users,
        )

        print("=== no-update control on eval users ===", flush=True)
        model, optimizer, loss_module, sampler = build_trainables(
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
        model, optimizer, loss_module, sampler = build_trainables(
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
        train_data = attach_tokens(stack_transition_samples(train_samples), train_samples)
        eval_data = attach_tokens(stack_transition_samples(eval_samples), eval_samples)
        del train_samples, eval_samples
        save_walk_cache(
            cache_path,
            {
                "dataset": args.dataset,
                "train_users": train_users,
                "eval_users": eval_users,
                "pinned": pinned,
                "control_records": control_records,
                "train_records": train_records,
                "eval_rank": eval_rank,
                "sparse_log": sparse_log,
                "initial_table": initial_table,
                "train_data": _batch_to_cache(train_data),
                "eval_data": _batch_to_cache(eval_data),
            },
        )
        if args.walk_only:
            print(f"walk-only done, cache={os.path.abspath(cache_path)}", flush=True)
            return

    train_idx = torch.where(train_data.interaction_indices <= args.train_visit_end)[0]
    val_idx = torch.where(train_data.interaction_indices > args.train_visit_end)[0]
    dim = int(train_data.u_stale.shape[-1])
    print(
        f"training sidecar v2 n_train={int(train_idx.numel())} "
        f"n_val={int(val_idx.numel())} n_eval={len(eval_data)} "
        f"has_tokens={getattr(train_data, 'tokens', None) is not None}",
        flush=True,
    )

    print("=== train sidecar v2 ===", flush=True)
    sidecar_v2 = RecencyDeltaAttentionV2(
        dim=dim,
        hidden=args.sidecar_v2_hidden,
        n_heads=args.sidecar_v2_heads,
    )
    sidecar_v2, v2_report = train_sidecar_v2(
        sidecar_v2,
        train_data,
        train_idx,
        val_idx,
        device,
        epochs=args.sidecar_v2_epochs,
        batch_size=args.sidecar_batch_size,
        lr=args.sidecar_v2_lr,
    )
    del train_data
    v2_rows, v2_corrected = apply_sidecar_v2(sidecar_v2, eval_data, device)
    print("=== sidecar v2 NDCG@50 ===", flush=True)
    merge_ranking(
        v2_rows,
        eval_rank,
        sidecar_ranking(
            corrected=v2_corrected,
            eval_data=eval_data,
            rank_payloads=eval_rank,
            sparse_log=sparse_log,
            initial_table=initial_table,
            device=device,
            ndcg_k=args.ndcg_k,
            isolated_users=args.isolated_users,
        ),
    )
    torch.save(
        {
            "state_dict": sidecar_v2.state_dict(),
            "hidden": args.sidecar_v2_hidden,
            "n_heads": args.sidecar_v2_heads,
            "dim": dim,
        },
        os.path.join(args.output_dir, "attention_sidecar_v2.pt"),
    )

    last = args.max_visits
    compare_path = os.path.join(args.output_dir, "visit_angle_sidecar_v2.png")
    plot_compare(control_records, v2_rows, args.train_visit_end, compare_path)
    v2_last = last_visit_metrics(v2_rows, last)
    print("=== sidecar v2 last-visit ===", flush=True)
    print(json.dumps(v2_last, indent=2), flush=True)

    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in control_records:
            handle.write(json.dumps(row) + "\n")
        for row in train_records:
            handle.write(json.dumps(row) + "\n")
        for row in v2_rows:
            handle.write(json.dumps({"mode": "sidecar_v2_eval", **row}) + "\n")

    summary = {
        "dataset": args.dataset,
        "train_users": train_users,
        "eval_users": eval_users,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "max_seq_len": max_seq_len,
        "train_visit_end": args.train_visit_end,
        "num_items": num_items,
        "setup_json": os.path.abspath(args.setup_json),
        "seq_csv": os.path.abspath(args.seq_csv),
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "heatmap_args": {
            key: setup_args.get(key)
            for key in (
                "max_seq_len",
                "min_user_len",
                "max_users",
                "min_item_freq",
                "max_items",
            )
        },
        "protocol": {
            "trainer_updates_dense": False,
            "weight_decay": 0.0,
            "shared_item_table": not args.isolated_users,
            "isolated_users": bool(args.isolated_users),
            "lazy_kv_init": True,
            "window": "last_prefill_plus_visits",
            "restrict_to_setup_users": bool(args.restrict_to_setup_users),
            "sidecar": "RecencyDeltaAttentionV2",
            "eval_users_held_out_from_sidecar": True,
            "angle": "raw_no_baseline_subtraction",
            "sidecar_recency_divisor": float(args.recency_divisor),
            "ranking": "next_click_before_append",
            "ndcg_k": args.ndcg_k,
            "sampled_rank_count": args.sampled_rank_count,
            "catalog_size": num_items,
            "emb_lr": args.emb_lr,
            "num_negatives": args.num_negatives,
            "sidecar_v2_hidden": args.sidecar_v2_hidden,
            "sidecar_v2_heads": args.sidecar_v2_heads,
        },
        "sidecar_v2_report": v2_report,
        "no_update_eval_angle_visit1": mean_at(control_records, "angle_deg", 1),
        "no_update_eval_angle_last": mean_at(control_records, "angle_deg", last),
        "v2": v2_last,
        "plot": os.path.abspath(compare_path),
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps({"dataset": summary["dataset"], "v2": summary["v2"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
