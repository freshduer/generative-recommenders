#!/usr/bin/env python3
"""Train a KuaiRand HSTU anchor strictly before the online evaluation period."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import fbgemm_gpu  # noqa: F401
import torch

from kuairand_temporal_common import (
    DEFAULT_ANCHOR_LOG,
    build_anchor_data,
    save_manifest,
)

_train_path = os.path.join(REPO_ROOT, "scripts", "train_kuairand_hstu_b5_full.py")
_spec = importlib.util.spec_from_file_location("kuairand_full_train", _train_path)
assert _spec and _spec.loader
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)

build_hstu = _train.build_hstu
eval_next_item = _train.eval_next_item
set_seed = _train.set_seed
train_epochs = _train.train_epochs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--anchor-log", default=DEFAULT_ANCHOR_LOG)
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_temporal_anchor",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--prefixes-per-user", type=int, default=48)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-negatives", type=int, default=4096)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--num-epochs", type=int, default=80)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--early-stop-patience", type=int, default=4)
    p.add_argument("--lr-decay-every", type=int, default=20)
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument("--eval-sampled-negatives", type=int, default=999)
    p.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Read at most this many anchor rows (smoke tests only; 0=all).",
    )
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    train_examples, eval_examples, item2id, _seqs, meta = build_anchor_data(
        anchor_log=args.anchor_log,
        max_users=args.max_users,
        max_items=args.max_items,
        min_item_freq=args.min_item_freq,
        max_seq_len=args.max_seq_len,
        prefixes_per_user=args.prefixes_per_user,
        max_rows=args.max_rows,
    )
    if len(train_examples) < args.batch_size:
        raise RuntimeError(
            f"too few training examples: {len(train_examples)} < {args.batch_size}"
        )

    manifest_path = os.path.join(args.output_dir, "temporal_manifest.json")
    save_manifest(manifest_path, item2id, meta)
    setup = {"args": vars(args), "meta": meta, "manifest": manifest_path}
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)

    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    print(model.debug_str(), flush=True)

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

    best_path = os.path.join(args.output_dir, "checkpoint_best.pt")
    if os.path.isfile(best_path):
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
    final_eval = eval_next_item(
        model,
        eval_examples,
        args.max_seq_len,
        device,
        batch_size=min(64, args.batch_size),
        sampled_negatives=args.eval_sampled_negatives,
        eval_seed=args.seed,
    )
    with open(os.path.join(args.output_dir, "temporal_train_summary.json"), "w") as f:
        json.dump(
            {
                "manifest": os.path.abspath(manifest_path),
                "checkpoint_best": os.path.abspath(best_path),
                "final_eval": final_eval,
                "train_logs_tail": logs[-5:],
            },
            f,
            indent=2,
        )
    print(json.dumps(final_eval, indent=2), flush=True)


if __name__ == "__main__":
    main()
