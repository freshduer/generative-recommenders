#!/usr/bin/env python3
"""Prepare a chronological dataset artifact and train an anchor-only HSTU."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch


def load_script(name: str, filename: str):
    path = os.path.join(REPO_ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_train = load_script("generic_temporal_train", "train_kuairand_hstu_b5_full.py")
build_hstu = _train.build_hstu
eval_next_item = _train.eval_next_item
set_seed = _train.set_seed
train_epochs = _train.train_epochs


def load_recflow_events(path: str) -> pd.DataFrame:
    """RecFlow daily feathers: request_timestamp is already milliseconds."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.feather")))
    elif path.endswith(".feather"):
        files = [path]
    else:
        files = sorted(glob.glob(path))
    if not files:
        raise FileNotFoundError(f"no RecFlow feathers under {path}")
    frames: List[pd.DataFrame] = []
    columns = ["user_id", "video_id", "request_timestamp", "effective_view"]
    for feather_path in files:
        chunk = pd.read_feather(feather_path, columns=columns)
        chunk = chunk[chunk.effective_view == 1][
            ["user_id", "video_id", "request_timestamp"]
        ]
        frames.append(chunk)
        print(
            f"recflow {os.path.basename(feather_path)} "
            f"positives={len(chunk)}",
            flush=True,
        )
    frame = pd.concat(frames, ignore_index=True)
    return frame.rename(
        columns={"video_id": "item_id", "request_timestamp": "time_ms"}
    )[["user_id", "item_id", "time_ms"]]


def load_events(dataset: str, path: str) -> pd.DataFrame:
    if dataset == "ml-1m":
        frame = pd.read_csv(
            path,
            sep="::",
            engine="python",
            names=["user_id", "item_id", "rating", "timestamp"],
            usecols=[0, 1, 3],
        )
    elif dataset == "ml-20m":
        frame = pd.read_csv(
            path,
            usecols=["userId", "movieId", "timestamp"],
        ).rename(columns={"userId": "user_id", "movieId": "item_id"})
    elif dataset == "amazon-books":
        frame = pd.read_csv(
            path,
            names=["user_id", "item_id", "rating", "timestamp"],
            usecols=[0, 1, 3],
            dtype={"user_id": "string", "item_id": "string", "timestamp": "int64"},
        )
    elif dataset == "kuairec":
        frame = pd.read_csv(
            path,
            usecols=["user_id", "video_id", "timestamp", "watch_ratio"],
        )
        frame = frame[frame.watch_ratio >= 1.0].rename(
            columns={"video_id": "item_id"}
        )[["user_id", "item_id", "timestamp"]]
    elif dataset == "recflow":
        frame = load_recflow_events(path)
        frame["_row_order"] = np.arange(len(frame), dtype=np.int64)
        return frame.sort_values(["time_ms", "_row_order"], kind="stable").reset_index(
            drop=True
        )
    else:
        raise ValueError(dataset)
    frame["time_ms"] = (frame["timestamp"].astype("float64") * 1000).round().astype(
        "int64"
    )
    frame = frame[["user_id", "item_id", "time_ms"]]
    frame["_row_order"] = np.arange(len(frame), dtype=np.int64)
    return frame.sort_values(["time_ms", "_row_order"], kind="stable").reset_index(
        drop=True
    )


def chronological_split(
    frame: pd.DataFrame, anchor_fraction: float
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    split_position = min(max(int(len(frame) * anchor_fraction), 1), len(frame) - 1)
    cutoff = int(frame.iloc[split_position].time_ms)
    anchor = frame[frame.time_ms < cutoff].copy()
    online = frame[frame.time_ms >= cutoff].copy()
    if anchor.empty or online.empty:
        raise RuntimeError("chronological split produced an empty side")
    return anchor, online, cutoff


def build_sequences_and_examples(
    anchor: pd.DataFrame,
    max_seq_len: int,
    prefixes_per_user: int,
) -> Tuple[
    Dict[int, List[Tuple[int, int]]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    sequences: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, item, timestamp in anchor[
        ["user_idx", "mapped_item", "time_ms"]
    ].itertuples(index=False):
        sequences[int(uid)].append((int(item), int(timestamp)))

    train_examples: List[Dict[str, Any]] = []
    eval_examples: List[Dict[str, Any]] = []
    for uid, pairs in sequences.items():
        if len(pairs) < 8:
            continue
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        ids = [item for item, _ts in train_pairs]
        timestamps = [ts for _item, ts in train_pairs]
        stride = max(1, len(ids) // max(prefixes_per_user, 1))
        for end in range(4, len(ids), stride):
            prefix_ids = ids[:end]
            prefix_ts = timestamps[:end]
            train_examples.append(
                {
                    "user_id": uid,
                    "history": prefix_ids[:-1],
                    "history_ts": prefix_ts[:-1],
                    "target": prefix_ids[-1],
                }
            )
        full_ids = [item for item, _ts in pairs]
        full_ts = [ts for _item, ts in pairs]
        eval_examples.append(
            {
                "user_id": uid,
                "history": full_ids[:-1][-max_seq_len:],
                "history_ts": full_ts[:-1][-max_seq_len:],
                "target": full_ids[-1],
            }
        )
    # Keep only the suffix used at serving/update time to avoid multi-GB artifacts.
    truncated = {
        uid: pairs[-max_seq_len:] for uid, pairs in sequences.items()
    }
    return truncated, train_examples, eval_examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ml-1m", "ml-20m", "amazon-books", "kuairec", "recflow"],
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--anchor-fraction", type=float, default=0.7)
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--max-items", type=int, default=80000)
    parser.add_argument("--min-item-freq", type=int, default=5)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--prefixes-per-user", type=int, default=8)
    parser.add_argument("--max-train-examples", type=int, default=160000)
    parser.add_argument("--max-eval-examples", type=int, default=2000)
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--n-blocks", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-negatives", type=int, default=2048)
    parser.add_argument("--softmax-temperature", type=float, default=0.05)
    parser.add_argument("--num-epochs", type=int, default=15)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"loading dataset={args.dataset} path={args.data_path}", flush=True)
    frame = load_events(args.dataset, args.data_path)
    anchor, online, cutoff = chronological_split(frame, args.anchor_fraction)

    user_counts = anchor.groupby("user_id", sort=False).size().sort_values(
        ascending=False
    )
    selected_users = (
        user_counts.head(args.max_users).index
        if args.max_users > 0
        else user_counts.index
    )
    user_to_idx = {user: index for index, user in enumerate(selected_users)}
    anchor = anchor[anchor.user_id.isin(selected_users)].copy()
    online = online[online.user_id.isin(selected_users)].copy()
    anchor["user_idx"] = anchor.user_id.map(user_to_idx).astype("int64")
    online["user_idx"] = online.user_id.map(user_to_idx).astype("int64")

    item_counts = anchor.groupby("item_id", sort=False).size().sort_values(
        ascending=False
    )
    kept_items = item_counts[item_counts >= args.min_item_freq].head(
        args.max_items
    ).index
    item_to_idx = {item: index + 1 for index, item in enumerate(kept_items)}
    anchor["mapped_item"] = anchor.item_id.map(item_to_idx)
    online["mapped_item"] = online.item_id.map(item_to_idx)
    anchor_oov = int(anchor.mapped_item.isna().sum())
    online_oov = int(online.mapped_item.isna().sum())
    anchor = anchor[anchor.mapped_item.notna()].copy()
    online = online[online.mapped_item.notna()].copy()
    anchor["mapped_item"] = anchor.mapped_item.astype("int64")
    online["mapped_item"] = online.mapped_item.astype("int64")

    sequences, train_examples, eval_examples = build_sequences_and_examples(
        anchor, args.max_seq_len, args.prefixes_per_user
    )
    rng = np.random.default_rng(args.seed)
    if len(train_examples) > args.max_train_examples:
        indices = rng.choice(
            len(train_examples), args.max_train_examples, replace=False
        )
        train_examples = [train_examples[int(index)] for index in indices]
    if len(eval_examples) > args.max_eval_examples:
        indices = rng.choice(len(eval_examples), args.max_eval_examples, replace=False)
        eval_examples = [eval_examples[int(index)] for index in indices]
    if len(train_examples) < args.batch_size:
        raise RuntimeError(f"too few train examples: {len(train_examples)}")

    online_events = torch.as_tensor(
        online[["user_idx", "mapped_item", "time_ms"]].to_numpy(dtype=np.int64)
    )
    artifact = {
        "version": 1,
        "dataset": args.dataset,
        "cutoff_time_ms": cutoff,
        "num_items": len(item_to_idx),
        "num_users": len(user_to_idx),
        "max_seq_len": args.max_seq_len,
        "anchor_histories": sequences,
        "online_events": online_events,
        "meta": {
            "data_path": os.path.abspath(args.data_path),
            "anchor_fraction": args.anchor_fraction,
            "anchor_events_in_vocab": len(anchor),
            "online_events_in_vocab": len(online),
            "anchor_oov": anchor_oov,
            "online_oov": online_oov,
            "n_train_examples": len(train_examples),
            "n_eval_examples": len(eval_examples),
            "raw_start_ms": int(frame.time_ms.min()),
            "raw_end_ms": int(frame.time_ms.max()),
        },
    }
    artifact_path = os.path.join(args.output_dir, "temporal_stream.pt")
    torch.save(artifact, artifact_path)

    model = build_hstu(
        num_items=len(item_to_idx),
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    train_logs = train_epochs(
        model=model,
        train_examples=train_examples,
        eval_examples=eval_examples,
        num_items=len(item_to_idx),
        max_seq=args.max_seq_len,
        device=device,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        num_negatives=min(args.num_negatives, max(len(item_to_idx) - 1, 1)),
        num_epochs=args.num_epochs,
        seed=args.seed,
        output_dir=args.output_dir,
        eval_every=max(1, args.num_epochs // 3),
        save_every=max(1, args.num_epochs // 3),
        weight_decay=args.weight_decay,
        softmax_temperature=args.softmax_temperature,
        early_stop_patience=3,
        eval_sampled_negatives=min(999, max(len(item_to_idx) - 1, 1)),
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
        sampled_negatives=min(999, max(len(item_to_idx) - 1, 1)),
        eval_seed=args.seed,
    )
    summary = {
        "dataset": args.dataset,
        "artifact": os.path.abspath(artifact_path),
        "checkpoint": os.path.abspath(best_path),
        "final_eval": final_eval,
        "artifact_meta": artifact["meta"],
        "num_items": len(item_to_idx),
        "num_users": len(user_to_idx),
        "train_logs_tail": train_logs[-3:],
        "args": vars(args),
    }
    with open(os.path.join(args.output_dir, "temporal_anchor_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
