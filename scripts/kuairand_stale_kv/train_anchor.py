#!/usr/bin/env python3
"""Train a canonical April-only HSTU anchor and immutable vocabulary manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch

from kuairand_temporal_common import build_anchor_data, save_manifest
from train_kuairand_hstu_b5_full import eval_next_item, train_epochs

from data import DEFAULT_ANCHOR_LOG, sha256_file
from modeling import build_hstu, set_seed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--anchor-log", default=DEFAULT_ANCHOR_LOG)
    result.add_argument(
        "--output-dir", default="results/kuairand_stale_kv/anchor_l1024"
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260814)
    result.add_argument("--max-users", type=int, default=1000)
    result.add_argument("--max-items", type=int, default=80000)
    result.add_argument("--min-item-freq", type=int, default=5)
    result.add_argument("--max-seq-len", type=int, default=1024)
    result.add_argument("--prefixes-per-user", type=int, default=48)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--lr", type=float, default=5e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=1024)
    result.add_argument("--softmax-temperature", type=float, default=0.05)
    result.add_argument("--num-epochs", type=int, default=30)
    result.add_argument("--eval-every", type=int, default=5)
    result.add_argument("--save-every", type=int, default=5)
    result.add_argument("--early-stop-patience", type=int, default=4)
    result.add_argument("--lr-decay-every", type=int, default=15)
    result.add_argument("--lr-decay-factor", type=float, default=0.5)
    result.add_argument("--eval-sampled-negatives", type=int, default=999)
    result.add_argument("--max-rows", type=int, default=0)
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    train_examples, eval_examples, item2id, _sequences, meta = (
        build_anchor_data(
            anchor_log=args.anchor_log,
            max_users=args.max_users,
            max_items=args.max_items,
            min_item_freq=args.min_item_freq,
            max_seq_len=args.max_seq_len,
            prefixes_per_user=args.prefixes_per_user,
            max_rows=args.max_rows,
        )
    )
    if len(train_examples) < args.batch_size:
        raise RuntimeError("too few April training examples")
    manifest_path = os.path.join(args.output_dir, "temporal_manifest.json")
    save_manifest(manifest_path, item2id, meta)
    with open(os.path.join(args.output_dir, "setup.json"), "w") as handle:
        json.dump(
            {
                "args": vars(args),
                "meta": meta,
                "manifest": os.path.abspath(manifest_path),
                "anchor_log_sha256": sha256_file(args.anchor_log),
            },
            handle,
            indent=2,
        )

    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    logs = train_epochs(
        model=model,
        train_examples=train_examples,
        eval_examples=eval_examples,
        num_items=meta["num_items"],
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
    if not os.path.isfile(checkpoint_path):
        raise RuntimeError("training did not create checkpoint_best.pt")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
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
        "manifest": os.path.abspath(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "best_epoch": checkpoint.get("epoch"),
        "final_eval": final_eval,
        "train_tail": logs[-5:],
    }
    with open(os.path.join(args.output_dir, "anchor_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

