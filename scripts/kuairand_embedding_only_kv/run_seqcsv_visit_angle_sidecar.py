#!/usr/bin/env python3
"""Shared-table embedding-only frozen-KV + attention sidecar on seq-CSV datasets.

Protocol matches the KuaiRand-1K run that showed gradual angle growth:
  - freeze HSTU dense weights
  - one shared item table; users interleaved by timestamp
  - lazy KV init on a user's first visit (visit 1 ≈ 0)
  - only item embeddings update
  - take the last (prefill + visits) tokens so the window matches heatmap training

Use --dataset {kuairand27k,recflow,taobao,tenrec} or pass paths explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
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


DATASETS: Dict[str, Dict[str, Any]] = {
    "kuairand27k": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/kuairand27k_hstu/sequences.csv"),
        "setup_json": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/kuairand27k_b5_l1024/setup.json"
        ),
        "checkpoint": os.path.join(
            REPO_ROOT,
            "results/attention_qk_heatmap/kuairand27k_b5_l1024/checkpoint_best.pt",
        ),
        "max_seq_len": 1024,
        "recency_divisor": 3_600_000.0,
    },
    "recflow": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/recflow_hstu/sequences.csv"),
        "setup_json": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/recflow_b5_l1024/setup.json"
        ),
        "checkpoint": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/recflow_b5_l1024/checkpoint_best.pt"
        ),
        "max_seq_len": 1024,
        "recency_divisor": 3_600_000.0,
    },
    "taobao": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/taobao_hstu/sequences.csv"),
        "setup_json": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/taobao_b5_l400/setup.json"
        ),
        "checkpoint": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/taobao_b5_l400/checkpoint_best.pt"
        ),
        "max_seq_len": 400,
        "recency_divisor": 3_600_000.0,
    },
    "tenrec": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/tenrec_hstu/sequences.csv"),
        "setup_json": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/tenrec_b5_l1024/setup.json"
        ),
        "checkpoint": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/tenrec_b5_l1024/checkpoint_best.pt"
        ),
        "max_seq_len": 1024,
        "recency_divisor": 3_600_000.0,
    },
    "kuaisar": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/kuaisar_hstu/sequences.csv"),
        "setup_json": os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/kuaisar_b5_l1024/setup.json"
        ),
        "checkpoint": os.path.join(
            REPO_ROOT,
            "results/attention_qk_heatmap/kuaisar_b5_l1024/checkpoint_best.pt",
        ),
        "max_seq_len": 1024,
        "recency_divisor": 3_600_000.0,
    },
    "kuairec": {
        "seq_csv": os.path.join(REPO_ROOT, "tmp/kuairec_hstu/sequences.csv"),
        "setup_json": os.path.join(REPO_ROOT, "tmp/kuairec_hstu/setup_walk.json"),
        "checkpoint": os.path.join(
            REPO_ROOT,
            "results/attention_qk_heatmap/kuairec_b5_fullseq/checkpoint_best.pt",
        ),
        "max_seq_len": 200,
        "recency_divisor": 3_600_000.0,
    },
}


def _parse_int_list(text: str) -> List[int]:
    value = str(text).strip()
    if not value:
        return []
    if value.startswith("["):
        parsed = json.loads(value)
        return [int(v) for v in parsed]
    return [int(v) for v in value.split(",") if v != ""]


def load_setup(setup_json: str) -> Tuple[Dict[int, int], int, List[int], Dict[str, Any]]:
    payload = json.load(open(setup_json))
    meta = payload.get("meta", payload)
    raw_map = meta.get("item2id") or {}
    item2id = {int(key): int(value) for key, value in raw_map.items()}
    num_items = int(meta["num_items"])
    if not item2id:
        raise RuntimeError(f"{setup_json} has empty item2id")
    max_id = max(item2id.values())
    if max_id != num_items:
        raise RuntimeError(
            f"{setup_json}: max mapped id {max_id} != num_items {num_items}"
        )
    user_ids = [int(uid) for uid in (meta.get("user_ids") or [])]
    return item2id, num_items, user_ids, payload.get("args") or {}


def load_last_window(
    seq_csv: str,
    item2id: Dict[int, int],
    *,
    prefill_len: int,
    max_visits: int,
    restrict_users: Sequence[int] | None,
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]]]:
    keep = prefill_len + max_visits
    allowed = set(int(uid) for uid in restrict_users) if restrict_users else None
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    print(
        f"loading last-window sequences from {seq_csv} "
        f"(prefill={prefill_len} visits={max_visits} restrict={len(allowed) if allowed is not None else 'all'})",
        flush=True,
    )
    anchor: Dict[int, List[Tuple[int, int]]] = {}
    online: Dict[int, List[Tuple[int, int]]] = {}
    n_rows = 0
    n_kept = 0
    with open(seq_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            n_rows += 1
            uid = int(row["user_id"])
            if allowed is not None and uid not in allowed:
                continue
            ids = _parse_int_list(row["sequence_item_ids"])
            timestamps = _parse_int_list(row["sequence_timestamps"])
            if len(ids) != len(timestamps):
                raise RuntimeError(f"user {uid}: ids/ts length mismatch")
            pairs = [
                (item2id[int(item_id)], int(timestamp))
                for item_id, timestamp in zip(ids, timestamps)
                if int(item_id) in item2id
            ]
            if len(pairs) < keep:
                continue
            window = pairs[-keep:]
            anchor[uid] = window[:prefill_len]
            online[uid] = window[prefill_len:]
            n_kept += 1
    print(
        f"csv_rows={n_rows} users_with_window={n_kept} "
        f"(need {keep} mapped clicks)",
        flush=True,
    )
    return anchor, online


def safe_load_checkpoint(
    model: torch.nn.Module, ckpt_path: str, device: torch.device
) -> Dict[str, Any]:
    abs_ckpt = os.path.abspath(ckpt_path)
    if not os.path.isfile(abs_ckpt):
        raise FileNotFoundError(abs_ckpt)
    state = torch.load(abs_ckpt, map_location=device, weights_only=False)
    sd = state.get("model_state_dict", state)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    info = {
        "path": abs_ckpt,
        "epoch": state.get("epoch"),
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
    print(
        f"loaded checkpoint (read-only, stripped module., strict) {abs_ckpt} "
        f"epoch={info['epoch']} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return info


def build_trainables(args, num_items: int, max_seq_len: int, device: torch.device):
    model = build_hstu(
        num_items=num_items,
        max_seq=max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    safe_load_checkpoint(model, args.checkpoint, device)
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
    result.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    result.add_argument("--seq-csv", default="")
    result.add_argument("--setup-json", default="")
    result.add_argument("--checkpoint", default="")
    result.add_argument("--output-dir", default="")
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--n-train-users", type=int, default=300)
    result.add_argument("--n-eval-users", type=int, default=50)
    result.add_argument("--prefill-len", type=int, default=128)
    result.add_argument("--max-visits", type=int, default=200)
    result.add_argument("--max-seq-len", type=int, default=0)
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
    result.add_argument("--recency-divisor", type=float, default=0.0)
    result.add_argument(
        "--restrict-to-setup-users",
        dest="restrict_to_setup_users",
        action="store_true",
        default=True,
        help="Only use users from heatmap setup.json user_ids",
    )
    result.add_argument(
        "--all-csv-users",
        dest="restrict_to_setup_users",
        action="store_false",
        help="Use any CSV user with a long enough mapped sequence",
    )
    result.add_argument(
        "--shared-item-table",
        dest="isolated_users",
        action="store_false",
        default=False,
        help="Shared catalog (KuaiRand-style). This is the default.",
    )
    result.add_argument(
        "--isolated-users",
        dest="isolated_users",
        action="store_true",
        help="Reset item table per user (ML-style; usually hides cross-user drift)",
    )
    return result


def apply_dataset_defaults(args: argparse.Namespace) -> None:
    spec = DATASETS[args.dataset]
    if not args.seq_csv:
        args.seq_csv = spec["seq_csv"]
    if not args.setup_json:
        args.setup_json = spec["setup_json"]
    if not args.checkpoint:
        args.checkpoint = spec["checkpoint"]
    if int(args.max_seq_len) <= 0:
        args.max_seq_len = int(spec["max_seq_len"])
    if float(args.recency_divisor) <= 0:
        args.recency_divisor = float(spec["recency_divisor"])
    if not args.output_dir:
        args.output_dir = (
            f"results/{args.dataset}_embedding_only_kv/"
            f"visit_angle_sidecar_u{args.n_train_users}_e{args.n_eval_users}_"
            f"v{args.max_visits}_shared"
        )


def main() -> None:
    args = parser().parse_args()
    apply_dataset_defaults(args)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    max_seq_len = int(args.max_seq_len)
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    item2id, num_items, setup_users, setup_args = load_setup(args.setup_json)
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
        f"{args.dataset} eligible_used={len(walk_users)} train={len(train_users)} "
        f"eval={len(eval_users)} pinned={pinned} num_items={num_items} "
        f"max_seq_len={max_seq_len} isolated_users={args.isolated_users}",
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
            "sidecar": "RecencyDeltaAttention",
            "eval_users_held_out_from_sidecar": True,
            "angle": "raw_no_baseline_subtraction",
            "sidecar_recency_divisor": float(args.recency_divisor),
            "ranking": "next_click_before_append",
            "ndcg_k": args.ndcg_k,
            "sampled_rank_count": args.sampled_rank_count,
            "catalog_size": num_items,
            "emb_lr": args.emb_lr,
            "num_negatives": args.num_negatives,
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
