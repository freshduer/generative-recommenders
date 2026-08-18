#!/usr/bin/env python3
"""Train MovieLens-1M HSTU only on each user's prefix (April analog).

The official ep100 checkpoint has already seen almost the whole sequence.
This script trains from scratch on the first --prefill-len ratings only.
Suffix clicks are never history or targets. The item table keeps the official
3952-id layout so later online items exist, but suffix interactions do not
update parameters here.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from typing import Any, Dict, List, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import pandas as pd
import torch

from data import sha256_file  # noqa: E402
from modeling import build_hstu, set_seed  # noqa: E402
from run_ml1m_true_kv_stationary import ML1M_MAX_ITEM_ID  # noqa: E402
from train_kuairand_hstu_b5_full import eval_next_item, train_epochs  # noqa: E402


DEFAULT_SEQ_CSV = os.path.join(REPO_ROOT, "tmp/ml-1m/sasrec_format.csv")


def _parse_int_list(value) -> List[int]:
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        return [int(v) for v in ast.literal_eval(text)]
    return [int(v) for v in text.split(",") if v != ""]


def build_prefix_examples(
    seq_csv: str,
    *,
    prefill_len: int,
    max_item_id: int,
    prefixes_per_user: int,
    min_prefix_len: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    print(f"loading ml-1m sequences from {seq_csv}", flush=True)
    frame = pd.read_csv(seq_csv)
    train_examples: List[Dict[str, Any]] = []
    eval_examples: List[Dict[str, Any]] = []
    n_users = 0
    n_walk_eligible = 0
    prefix_items: set[int] = set()
    suffix_items: set[int] = set()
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
        prefix = pairs[:prefill_len]
        suffix = pairs[prefill_len:]
        prefix_items.update(item for item, _ in prefix)
        suffix_items.update(item for item, _ in suffix)
        if len(suffix) >= 80 and len(prefix) >= prefill_len:
            n_walk_eligible += 1
        if len(prefix) < min_prefix_len:
            continue
        n_users += 1
        uid = int(row.user_id)
        train_pairs = prefix[:-1]
        ids_only = [item for item, _ in train_pairs]
        ts_only = [timestamp for _, timestamp in train_pairs]
        if len(ids_only) >= 4:
            stride = max(1, len(ids_only) // max(prefixes_per_user, 1))
            for end in range(4, len(ids_only) + 1, stride):
                hist = ids_only[:end]
                hist_ts = ts_only[:end]
                train_examples.append(
                    {
                        "user_id": uid,
                        "history": hist[:-1],
                        "history_ts": hist_ts[:-1],
                        "target": hist[-1],
                    }
                )
        full_ids = [item for item, _ in prefix]
        full_ts = [timestamp for _, timestamp in prefix]
        eval_examples.append(
            {
                "user_id": uid,
                "history": full_ids[:-1],
                "history_ts": full_ts[:-1],
                "target": full_ids[-1],
            }
        )
    meta = {
        "seq_csv": os.path.abspath(seq_csv),
        "prefill_len": int(prefill_len),
        "max_item_id": int(max_item_id),
        "num_items": int(max_item_id),
        "n_prefix_users": n_users,
        "n_walk_eligible": n_walk_eligible,
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "n_prefix_items": len(prefix_items),
        "n_suffix_only_items": len(suffix_items - prefix_items),
        "prefixes_per_user": int(prefixes_per_user),
    }
    print(json.dumps(meta, indent=2), flush=True)
    if len(train_examples) < 128:
        raise RuntimeError(f"too few prefix train examples: {len(train_examples)}")
    return train_examples, eval_examples, meta


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--seq-csv", default=DEFAULT_SEQ_CSV)
    result.add_argument(
        "--output-dir",
        default="results/ml1m_embedding_only_kv/anchor_prefix64",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--prefill-len", type=int, default=64)
    result.add_argument("--min-prefix-len", type=int, default=8)
    result.add_argument("--prefixes-per-user", type=int, default=16)
    result.add_argument("--max-seq-len", type=int, default=200)
    result.add_argument("--max-item-id", type=int, default=ML1M_MAX_ITEM_ID)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--lr", type=float, default=1e-3)
    result.add_argument("--weight-decay", type=float, default=0.0)
    result.add_argument("--num-negatives", type=int, default=128)
    result.add_argument("--softmax-temperature", type=float, default=0.05)
    result.add_argument("--num-epochs", type=int, default=60)
    result.add_argument("--eval-every", type=int, default=2)
    result.add_argument("--save-every", type=int, default=10)
    result.add_argument("--early-stop-patience", type=int, default=6)
    result.add_argument("--lr-decay-every", type=int, default=20)
    result.add_argument("--lr-decay-factor", type=float, default=0.5)
    result.add_argument("--eval-sampled-negatives", type=int, default=999)
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_examples, eval_examples, meta = build_prefix_examples(
        args.seq_csv,
        prefill_len=args.prefill_len,
        max_item_id=args.max_item_id,
        prefixes_per_user=args.prefixes_per_user,
        min_prefix_len=args.min_prefix_len,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as handle:
        json.dump(
            {
                "args": vars(args),
                "meta": meta,
                "seq_csv_sha256": sha256_file(args.seq_csv),
                "leakage_contract": (
                    "Anchor training uses only the first prefill_len ratings of each "
                    "user. Suffix clicks are never history or sampled-softmax targets."
                ),
            },
            handle,
            indent=2,
        )

    model = build_hstu(
        num_items=int(args.max_item_id),
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    logs = train_epochs(
        model=model,
        train_examples=train_examples,
        eval_examples=eval_examples,
        num_items=int(args.max_item_id),
        max_seq=args.max_seq_len,
        device=device,
        batch_size=args.batch_size,
        lr=args.lr,
        num_negatives=args.num_negatives,
        num_epochs=args.num_epochs,
        seed=args.seed,
        output_dir=args.output_dir,
        eval_every=args.eval_every,
        save_every=args.save_every,
        weight_decay=args.weight_decay,
        softmax_temperature=args.softmax_temperature,
        early_stop_patience=args.early_stop_patience,
        lr_decay_every=args.lr_decay_every,
        lr_decay_factor=args.lr_decay_factor,
        eval_sampled_negatives=args.eval_sampled_negatives,
    )
    checkpoint_path = os.path.join(args.output_dir, "checkpoint_best.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    final_eval = eval_next_item(
        model,
        eval_examples,
        args.max_seq_len,
        device,
        batch_size=min(args.batch_size, 64),
        sampled_negatives=args.eval_sampled_negatives,
        eval_seed=args.seed,
    )
    summary = {
        "checkpoint": os.path.abspath(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "best_epoch": checkpoint.get("epoch"),
        "final_eval": final_eval,
        "train_tail": logs[-5:],
        "meta": meta,
    }
    with open(os.path.join(args.output_dir, "anchor_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
