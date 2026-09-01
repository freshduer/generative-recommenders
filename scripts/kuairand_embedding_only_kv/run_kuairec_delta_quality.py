#!/usr/bin/env python3
"""KuaiRec embedding-Δ → angle → NDCG fidelity without true-KV.

KuaiRec's incremental KV does not match full recompute (no-update control
angles already 20–50°). This walk measures the same quantity as the
KuaiRand/RecFlow figures by full-encoding with birth embeddings vs the
current item table.
"""

from __future__ import annotations

import argparse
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
import torch

from metrics import evaluate_embedding  # noqa: E402
from modeling import encode_with_embedding_table, pad_for_hstu, normalize_t  # noqa: E402
from run_seqcsv_visit_angle_sidecar import (  # noqa: E402
    apply_dataset_defaults,
    build_trainables,
    load_last_window,
    load_setup,
    parser as base_parser,
)
from run_visit_angle import make_example, select_users, train_one_click  # noqa: E402
from run_visit_angle_sidecar import split_users  # noqa: E402


def encode_with_token_embeddings(
    model,
    ids: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    token_emb: torch.Tensor,
) -> torch.Tensor:
    """token_emb is [1, max_seq, D], matching ids/timestamps padded width."""
    model.eval()
    padded_ids, padded_ts, padded_lengths = pad_for_hstu(ids, timestamps, lengths, 11)
    padded_emb = token_emb.new_zeros(
        padded_ids.size(0), padded_ids.size(1), token_emb.size(-1)
    )
    padded_emb[:, : token_emb.size(1)] = token_emb
    users = model.encode(
        past_lengths=padded_lengths,
        past_ids=padded_ids,
        past_embeddings=padded_emb,
        past_payloads={"timestamps": padded_ts},
    )
    return normalize_t(users.float())


def pack_seq(
    item_ids: List[int],
    timestamps: List[int],
    births: torch.Tensor,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    length = len(item_ids)
    ids = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    ts = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    ids[0, :length] = torch.tensor(item_ids, dtype=torch.long, device=device)
    ts[0, :length] = torch.tensor(timestamps, dtype=torch.long, device=device)
    lengths = torch.tensor([length], dtype=torch.long, device=device)
    birth = births.new_zeros(1, max_seq_len, births.size(-1))
    birth[0, :length] = births[:length]
    return ids, ts, lengths, birth.to(device)


def main() -> None:
    parser = base_parser()
    parser.set_defaults(
        dataset="kuairec",
        n_train_users=300,
        n_eval_users=50,
        prefill_len=64,
        max_visits=128,
        max_seq_len=200,
        output_dir="results/kuairec_embedding_only_kv/delta_quality_walk",
    )
    args = parser.parse_args()
    apply_dataset_defaults(args)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    max_seq_len = int(args.max_seq_len)
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    item2id, num_items, _setup_users, _setup_args = load_setup(args.setup_json)
    anchor, online = load_last_window(
        args.seq_csv,
        item2id,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        restrict_users=None,
    )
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
        pinned=ranked[: min(8, args.n_eval_users)],
    )
    walk_users = train_users + eval_users
    eval_set = set(eval_users)
    print(
        f"kuairec delta-quality train={len(train_users)} eval={len(eval_users)} "
        f"num_items={num_items} max_seq={max_seq_len} device={device}",
        flush=True,
    )

    model, optimizer, loss_module, sampler = build_trainables(
        args, num_items, max_seq_len, device
    )
    histories: Dict[int, List[int]] = {}
    hist_ts: Dict[int, List[int]] = {}
    births: Dict[int, torch.Tensor] = {}
    visits: Dict[int, int] = {}
    streams: Dict[int, List[Tuple[int, int]]] = {}
    cursors: Dict[int, int] = {}
    table = model._embedding_module._item_emb.weight.detach()
    for uid in walk_users:
        prefill = list(anchor[uid])[-args.prefill_len :]
        histories[uid] = [item for item, _ in prefill]
        hist_ts[uid] = [ts for _, ts in prefill]
        ids = torch.tensor(histories[uid], dtype=torch.long, device=device)
        births[uid] = table[ids].float().cpu()
        streams[uid] = list(online[uid][: args.max_visits])
        cursors[uid] = 0
        visits[uid] = 0

    remaining = sum(len(stream) for stream in streams.values())
    jsonl_path = os.path.join(args.output_dir, "per_visit.jsonl")
    handle = open(jsonl_path, "w")
    n_eval_rows = 0
    step = 0
    while remaining:
        next_uid = min(
            (uid for uid in walk_users if cursors[uid] < len(streams[uid])),
            key=lambda uid: streams[uid][cursors[uid]][1],
        )
        item_id, timestamp = streams[next_uid][cursors[next_uid]]
        cursors[next_uid] += 1
        remaining -= 1
        visits[next_uid] += 1
        visit = visits[next_uid]
        table = model._embedding_module._item_emb.weight.detach()

        if next_uid in eval_set:
            ids, ts, lengths, birth = pack_seq(
                histories[next_uid],
                hist_ts[next_uid],
                births[next_uid],
                max_seq_len,
                device,
            )
            valid = slice(0, int(lengths[0]))
            current = table[ids[:, valid]]
            mean_delta = float(
                (current - birth[:, valid]).float().norm(dim=-1).mean()
            )
            stale = encode_with_token_embeddings(model, ids, lengths, ts, birth)
            oracle = encode_with_embedding_table(model, ids, lengths, ts, table)
            cosine = float((stale * oracle).sum().clamp(-1.0, 1.0))
            angle = float(np.degrees(np.arccos(min(max(cosine, -1.0), 1.0))))
            catalog = evaluate_embedding(
                stale, oracle, int(item_id), table, k=int(args.ndcg_k)
            )
            row = {
                "user_id": int(next_uid),
                "visit": int(visit),
                "item_id": int(item_id),
                "seq_len": int(lengths[0]),
                "mean_delta": mean_delta,
                "stale_angle_deg": angle,
                "stale_fidelity_ndcg50": float(catalog["fidelity_ndcg10_vs_oracle"]),
            }
            handle.write(json.dumps(row) + "\n")
            n_eval_rows += 1

        example = make_example(next_uid, item_id, list(zip(histories[next_uid], hist_ts[next_uid])), max_seq_len)
        if example is not None:
            train_one_click(
                model, optimizer, loss_module, sampler, example, max_seq_len, device
            )

        table = model._embedding_module._item_emb.weight.detach()
        histories[next_uid].append(int(item_id))
        hist_ts[next_uid].append(int(timestamp))
        new_birth = table[int(item_id)].float().detach().cpu().unsqueeze(0)
        births[next_uid] = torch.cat([births[next_uid], new_birth], dim=0)
        if len(histories[next_uid]) > max_seq_len:
            drop = len(histories[next_uid]) - max_seq_len
            histories[next_uid] = histories[next_uid][drop:]
            hist_ts[next_uid] = hist_ts[next_uid][drop:]
            births[next_uid] = births[next_uid][drop:]

        step += 1
        if step % 200 == 0 or remaining == 0:
            print(
                f"  step={step} left={remaining} user={next_uid} visit={visit} "
                f"eval_rows={n_eval_rows}",
                flush=True,
            )

    handle.close()
    summary = {
        "dataset": "kuairec",
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": int(args.max_visits),
        "prefill_len": int(args.prefill_len),
        "n_eval_rows": n_eval_rows,
        "per_visit": os.path.abspath(jsonl_path),
        "protocol": "full_encode_birth_vs_current_item_table",
    }
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as out:
        json.dump(summary, out, indent=2)
    print(f"wrote {jsonl_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
