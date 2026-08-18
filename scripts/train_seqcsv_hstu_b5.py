#!/usr/bin/env python3
"""Train HSTU-b5 from a SASRec-style sequences.csv (KuaiSAR / RecFlow recipe)."""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

_kr_path = os.path.join(REPO_ROOT, "scripts", "train_kuairand_hstu_b5_full.py")
_spec = importlib.util.spec_from_file_location("kr_train_full", _kr_path)
assert _spec and _spec.loader
_kr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kr)

build_hstu = _kr.build_hstu
eval_next_item = _kr.eval_next_item
extract_heatmaps = _kr.extract_heatmaps
set_seed = _kr.set_seed
train_epochs = _kr.train_epochs


def _parse_int_list(text: str) -> List[int]:
    value = str(text).strip()
    if not value:
        return []
    if value.startswith("["):
        try:
            return [int(v) for v in json.loads(value)]
        except json.JSONDecodeError:
            return [int(v) for v in ast.literal_eval(value)]
    return [int(v) for v in value.split(",") if v != ""]


def load_seq_csv(
    seq_csv: str,
    *,
    dataset: str,
    max_users: int,
    min_user_len: int,
    max_seq_len: int,
    min_item_freq: int,
    max_items: int,
    prefixes_per_user: int,
    n_probe: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    csv.field_size_limit(sys.maxsize)
    print(f"loading {seq_csv} ...", flush=True)
    raw: Dict[int, List[Tuple[int, int]]] = {}
    with open(seq_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            user_id = int(row["user_id"])
            ids = _parse_int_list(row["sequence_item_ids"])
            timestamps = _parse_int_list(row["sequence_timestamps"])
            if len(ids) != len(timestamps) or len(ids) < min_user_len:
                continue
            raw[user_id] = list(zip(ids, timestamps))
    ranked = sorted(raw, key=lambda uid: (-len(raw[uid]), uid))
    if max_users > 0:
        ranked = ranked[:max_users]
    print(
        f"kept_users={len(ranked)} (min_user_len={min_user_len}) "
        f"top_len={len(raw[ranked[0]]) if ranked else 0}",
        flush=True,
    )
    if len(ranked) < 8:
        raise RuntimeError(f"only {len(ranked)} users have length>={min_user_len}")

    item_freq: Counter[int] = Counter()
    for user_id in ranked:
        item_freq.update(item_id for item_id, _ts in raw[user_id])
    keep_items = [item for item, count in item_freq.most_common(max_items) if count >= min_item_freq]
    item2id = {item: index + 1 for index, item in enumerate(keep_items)}
    print(
        f"kept_items={len(item2id)} (min_freq={min_item_freq}, max_items={max_items})",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for user_id in ranked:
        for item_id, timestamp in raw[user_id]:
            mapped = item2id.get(int(item_id))
            if mapped is None:
                continue
            seqs[int(user_id)].append((mapped, int(timestamp)))

    train_examples: List[Dict[str, Any]] = []
    eval_examples: List[Dict[str, Any]] = []
    users_used: List[int] = []
    for user_id in ranked:
        pairs = seqs.get(int(user_id), [])
        if len(pairs) < min_user_len:
            continue
        users_used.append(int(user_id))
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        ids = [item for item, _ts in train_pairs]
        timestamps = [ts for _item, ts in train_pairs]
        stride = max(1, len(ids) // max(prefixes_per_user, 1))
        for end in range(4, len(ids), stride):
            train_examples.append(
                {
                    "user_id": int(user_id),
                    "history": ids[:end][:-1],
                    "history_ts": timestamps[:end][:-1],
                    "target": ids[:end][-1],
                }
            )
        full_ids = [item for item, _ts in pairs]
        full_ts = [ts for _item, ts in pairs]
        eval_examples.append(
            {
                "user_id": int(user_id),
                "history": full_ids[:-1][-max_seq_len:],
                "history_ts": full_ts[:-1][-max_seq_len:],
                "target": full_ids[-1],
            }
        )

    ranked_probe = sorted(
        ((uid, len(seqs[int(uid)])) for uid in users_used),
        key=lambda pair: -pair[1],
    )
    probe_uids = [uid for uid, _length in ranked_probe[:n_probe]]
    probe_ids_l: List[List[int]] = []
    probe_ts_l: List[List[int]] = []
    probe_lens: List[int] = []
    for uid in probe_uids:
        pairs = seqs[int(uid)]
        ids = [item for item, _ts in pairs][-(max_seq_len + 1) : -1]
        timestamps = [ts for _item, ts in pairs][-(max_seq_len + 1) : -1]
        if len(ids) < 4:
            continue
        probe_ids_l.append(ids)
        probe_ts_l.append(timestamps)
        probe_lens.append(len(ids))

    width = max_seq_len
    batch = len(probe_ids_l)
    past_ids = torch.zeros(batch, width, dtype=torch.long)
    past_ts = torch.zeros(batch, width, dtype=torch.long)
    past_lengths = torch.zeros(batch, dtype=torch.long)
    for index, (ids, timestamps, length) in enumerate(
        zip(probe_ids_l, probe_ts_l, probe_lens)
    ):
        past_ids[index, :length] = torch.tensor(ids, dtype=torch.long)
        past_ts[index, :length] = torch.tensor(timestamps, dtype=torch.long)
        past_lengths[index] = length

    meta = {
        "dataset": dataset,
        "seq_csv": os.path.abspath(seq_csv),
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "n_probe": batch,
        "probe_user_ids": probe_uids[:batch],
        "probe_lengths": probe_lens,
        "num_items": len(item2id),
        "n_users_used": len(eval_examples),
        "user_ids": users_used,
        "min_user_len": min_user_len,
        "item2id": {str(key): int(value) for key, value in item2id.items()},
    }
    print(
        json.dumps({key: meta[key] for key in meta if key != "item2id"}, indent=2),
        flush=True,
    )
    return train_examples, eval_examples, meta, past_ids, past_lengths, past_ts


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", default="kuaisar")
    result.add_argument("--seq-csv", default="tmp/kuaisar_hstu/sequences.csv")
    result.add_argument(
        "--output-dir", default="results/attention_qk_heatmap/kuaisar_b5_l1024"
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260811)
    result.add_argument("--max-users", type=int, default=8000)
    result.add_argument("--min-user-len", type=int, default=328)
    result.add_argument("--n-probe", type=int, default=64)
    result.add_argument("--max-seq-len", type=int, default=1024)
    result.add_argument("--min-item-freq", type=int, default=5)
    result.add_argument("--max-items", type=int, default=80000)
    result.add_argument("--prefixes-per-user", type=int, default=16)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument("--batch-size", type=int, default=4)
    result.add_argument("--lr", type=float, default=5e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=2048)
    result.add_argument("--softmax-temperature", type=float, default=0.05)
    result.add_argument("--num-epochs", type=int, default=60)
    result.add_argument("--eval-every", type=int, default=5)
    result.add_argument("--save-every", type=int, default=5)
    result.add_argument("--early-stop-patience", type=int, default=4)
    result.add_argument("--lr-decay-every", type=int, default=20)
    result.add_argument("--lr-decay-factor", type=float, default=0.5)
    result.add_argument("--eval-sampled-negatives", type=int, default=999)
    result.add_argument("--eval-batch-size", type=int, default=2)
    result.add_argument("--heatmap-size", type=int, default=64)
    result.add_argument("--num-sample-heatmaps", type=int, default=0)
    result.add_argument("--min-sample-len", type=int, default=64)
    result.add_argument("--max-sample-len", type=int, default=128)
    result.add_argument("--sparsity-stride", type=int, default=16)
    result.add_argument("--max-sparsity-rows", type=int, default=4000)
    result.add_argument("--layers", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    result.add_argument("--skip-heatmaps", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} host={os.uname().nodename} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )
    train_examples, eval_examples, meta, probe_ids, probe_lengths, probe_ts = load_seq_csv(
        args.seq_csv,
        dataset=args.dataset,
        max_users=args.max_users,
        min_user_len=args.min_user_len,
        max_seq_len=args.max_seq_len,
        min_item_freq=args.min_item_freq,
        max_items=args.max_items,
        prefixes_per_user=args.prefixes_per_user,
        n_probe=args.n_probe,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as handle:
        json.dump({"args": vars(args), "meta": meta}, handle, indent=2)

    num_items = int(meta["num_items"])
    model = build_hstu(
        num_items=num_items,
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    if len(train_examples) < args.batch_size:
        raise RuntimeError(f"too few train examples: {len(train_examples)}")
    train_epochs(
        model=model,
        train_examples=train_examples,
        eval_examples=eval_examples,
        num_items=num_items,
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
        print(f"loaded best {best_path} epoch={state.get('epoch')}", flush=True)
    if not args.skip_heatmaps and int(probe_ids.size(0)) > 0:
        extract_heatmaps(
            model=model,
            past_ids=probe_ids,
            past_lengths=probe_lengths,
            past_ts=probe_ts,
            output_dir=args.output_dir,
            layers=args.layers,
            heatmap_size=args.heatmap_size,
            num_sample_heatmaps=args.num_sample_heatmaps,
            min_sample_len=args.min_sample_len,
            max_sample_len=args.max_sample_len,
            sparsity_stride=args.sparsity_stride,
            max_sparsity_rows=args.max_sparsity_rows,
            batch_size=args.eval_batch_size,
            device=device,
        )
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
