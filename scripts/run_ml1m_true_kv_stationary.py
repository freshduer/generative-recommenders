#!/usr/bin/env python3
"""
MovieLens-1M true KV-cache under stationary item-emb updates.

Same protocol as KuaiRand true_kv_stationary_v2:
  - freeze HSTU dense; emb-only SampledSoftmax updates
  - each user has one chronological sequence; split into cumulative visits
    (40 → 80 → … → 200)
  - true KV: freeze old K/V, append new tokens with CURRENT emb
  - oracle: full recompute with CURRENT emb

Vocab / arch aligned with the official ml-1m HSTU checkpoint
(max_item_id=3952 → emb rows=3953; movie ids are sparse but not remapped).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import torch

_kv_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
_spec = importlib.util.spec_from_file_location("kr_truekv", _kv_path)
assert _spec and _spec.loader
_kv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kv)

DEFAULT_SEQ_CSV = os.path.join(REPO_ROOT, "tmp/ml-1m/sasrec_format.csv")
DEFAULT_CKPT = (
    "ckpts/ml-1m-l200/"
    "HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_"
    "local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100"
)
ML1M_MAX_ITEM_ID = 3952


def _parse_int_list(x: Any) -> List[int]:
    s = str(x).strip()
    if not s:
        return []
    if s.startswith("["):
        return [int(v) for v in ast.literal_eval(s)]
    return [int(v) for v in s.split(",") if v != ""]


def load_ml1m_stationary_protocol(
    log_paths: Sequence[str],
    max_users: int,
    max_items: int,
    min_item_freq: int,
    max_seq_len: int,
    visit_len: int,
    n_visits: int,
    n_probe: int,
    prefixes_per_user: int,
    min_probe_tokens: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    log_paths[0] = sasrec_format.csv (chronological sequences).
    max_items is treated as max_item_id (3952), not unique-count.
    min_item_freq ignored (official ml-1m vocab, no remapping).
    """
    del min_item_freq  # official ids; keep signature compatible with kuairand loader
    csv_path = log_paths[0]
    print(f"loading ml-1m sequences from {csv_path}", flush=True)
    df = pd.read_csv(csv_path)
    seqs: Dict[int, List[Tuple[int, int]]] = {}
    for row in df.itertuples(index=False):
        uid = int(row.user_id)
        ids = _parse_int_list(row.sequence_item_ids)
        tss = _parse_int_list(row.sequence_timestamps)
        if len(ids) != len(tss):
            raise RuntimeError(f"user {uid}: ids/ts length mismatch")
        # keep only valid positive movie ids within emb table
        pairs = [
            (iid, int(ts))
            for iid, ts in zip(ids, tss)
            if 1 <= int(iid) <= max_items
        ]
        if pairs:
            seqs[uid] = pairs

    lengths = {u: len(v) for u, v in seqs.items()}
    ranked = sorted(lengths.items(), key=lambda x: -x[1])
    if max_users > 0:
        ranked = ranked[:max_users]

    need_hist = visit_len * n_visits
    probe_uids: List[int] = []
    for uid, ntok in ranked:
        if ntok >= min_probe_tokens and ntok > need_hist:
            probe_uids.append(int(uid))
        if len(probe_uids) >= n_probe:
            break
    if len(probe_uids) < n_probe:
        raise RuntimeError(
            f"only found {len(probe_uids)} probe users with >= {min_probe_tokens} tokens "
            f"(need {n_probe}); try lowering --n-probe or --min-probe-tokens"
        )
    probe_set = set(probe_uids)

    visits_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for uid in probe_uids:
        pairs = seqs[uid]
        vs = []
        for v in range(n_visits):
            L = (v + 1) * visit_len
            assert L <= max_seq_len
            hist_pairs = pairs[:L]
            ids = [x[0] for x in hist_pairs]
            tss = [x[1] for x in hist_pairs]
            target = pairs[L][0]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": ids,
                    "history_ts": tss,
                    "target": int(target),
                    "prefix_len": L,
                    "n_clicks_seen": L,
                }
            )
        visits_by_user[int(uid)] = vs

    train_examples: List[Dict[str, Any]] = []
    n_train_users = 0
    # Prefer non-probe long users for emb updates; fall back to full ranked pool.
    train_pool = [u for u, _ in ranked if u not in probe_set]
    if not train_pool:
        train_pool = [u for u, _ in ranked]
    for uid in train_pool:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        if len(train_pairs) < 5:
            continue
        n_train_users += 1
        ids = [x[0] for x in train_pairs]
        tss = [x[1] for x in train_pairs]
        stride = max(1, len(ids) // max(prefixes_per_user, 1))
        for t in range(4, len(ids), stride):
            hist = ids[:t]
            ts_hist = tss[:t]
            train_examples.append(
                {
                    "user_id": int(uid),
                    "history": hist[:-1],
                    "history_ts": ts_hist[:-1],
                    "target": hist[-1],
                }
            )

    # unique movie ids appearing in kept sequences (for logging)
    seen = set()
    for pairs in seqs.values():
        for iid, _ in pairs:
            seen.add(iid)

    meta = {
        "dataset": "ml-1m",
        "seq_csv": os.path.abspath(csv_path),
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "probe_click_counts": {str(u): int(len(seqs[u])) for u in probe_uids},
        "probe_raw_click_counts": {str(u): int(lengths[u]) for u in probe_uids},
        # LocalEmbeddingModule(num_items) → num_items+1 rows; must be max_item_id.
        "num_items": int(max_items),
        "n_unique_items_in_seqs": len(seen),
        "n_users_vocab": len(seqs) if max_users <= 0 else min(len(seqs), max_users),
        "n_users_total": len(seqs),
        "n_train_users": n_train_users,
        "n_train_examples": len(train_examples),
        "visit_len": visit_len,
        "n_visits": n_visits,
        "max_seq_len": max_seq_len,
        "prefixes_per_user": prefixes_per_user,
        "min_probe_tokens": min_probe_tokens,
        "probe_excluded_from_train": True,
        "vocab_aligned_official_ml1m": True,
    }
    print(
        json.dumps(
            {k: v for k, v in meta.items() if "probe_" not in k or k == "n_probe"},
            indent=2,
        ),
        flush=True,
    )
    return meta, train_examples, visits_by_user


def safe_load_checkpoint_ml1m(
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
        f"loaded ml-1m checkpoint (read-only, stripped module., strict) {abs_ckpt} "
        f"epoch={info['epoch']} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return info


def main() -> None:
    p = argparse.ArgumentParser(
        description="MovieLens-1M true KV stationary (split one seq into visits)."
    )
    p.add_argument("--seq-csv", default=DEFAULT_SEQ_CSV)
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/ml1m_true_kv_stationary",
    )
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument(
        "--max-users",
        type=int,
        default=0,
        help="0=all users eligible for probe/train ranking",
    )
    p.add_argument(
        "--max-items",
        type=int,
        default=ML1M_MAX_ITEM_ID,
        help="max movie id (= emb rows - 1)",
    )
    p.add_argument("--min-item-freq", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--visit-len", type=int, default=40)
    p.add_argument("--n-visits", type=int, default=5)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=16)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    # ml-1m catalog is small; 128 matches train gin, but larger OK for emb-only
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--rebuild-every", type=int, default=2)
    p.add_argument("--sanity-cos-threshold", type=float, default=0.999)
    p.add_argument("--immutability-atol", type=float, default=1e-5)
    p.add_argument("--expected-ckpt-md5", default="")
    args = p.parse_args()

    if not os.path.isfile(args.seq_csv):
        raise SystemExit(f"seq csv not found: {args.seq_csv}")
    if args.max_items != ML1M_MAX_ITEM_ID:
        print(
            f"WARNING: max_items={args.max_items} != official {ML1M_MAX_ITEM_ID}; "
            "checkpoint may fail to load",
            flush=True,
        )

    _kv.load_stationary_protocol = (
        lambda log_paths, max_users, max_items, min_item_freq, max_seq_len,
        visit_len, n_visits, n_probe, prefixes_per_user, min_probe_tokens:
        load_ml1m_stationary_protocol(
            log_paths,
            max_users,
            max_items,
            min_item_freq,
            max_seq_len,
            visit_len,
            n_visits,
            n_probe,
            prefixes_per_user,
            min_probe_tokens,
        )
    )
    _kv.safe_load_checkpoint = safe_load_checkpoint_ml1m

    argv = [
        "run_kuairand_true_kv_stationary.py",
        "--log-paths",
        args.seq_csv,
        "--output-dir",
        args.output_dir,
        "--checkpoint",
        args.checkpoint,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--max-users",
        str(args.max_users if args.max_users > 0 else 10**9),
        "--max-items",
        str(args.max_items),
        "--min-item-freq",
        str(args.min_item_freq),
        "--max-seq-len",
        str(args.max_seq_len),
        "--visit-len",
        str(args.visit_len),
        "--n-visits",
        str(args.n_visits),
        "--n-probe",
        str(args.n_probe),
        "--min-probe-tokens",
        str(args.min_probe_tokens),
        "--prefixes-per-user",
        str(args.prefixes_per_user),
        "--dim",
        str(args.dim),
        "--n-blocks",
        str(args.n_blocks),
        "--dropout",
        str(args.dropout),
        "--batch-size",
        str(args.batch_size),
        "--num-negatives",
        str(args.num_negatives),
        "--softmax-temperature",
        str(args.softmax_temperature),
        "--emb-lr",
        str(args.emb_lr),
        "--weight-decay",
        str(args.weight_decay),
        "--burn-in-steps",
        str(args.burn_in_steps),
        "--gap",
        str(args.gap),
        "--rebuild-every",
        str(args.rebuild_every),
        "--sanity-cos-threshold",
        str(args.sanity_cos_threshold),
        "--immutability-atol",
        str(args.immutability_atol),
        "--expected-ckpt-md5",
        args.expected_ckpt_md5,
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        _kv.main()
    finally:
        sys.argv = old_argv
        res_path = os.path.join(args.output_dir, "results.json")
        if os.path.isfile(res_path):
            with open(res_path) as f:
                results = json.load(f)
            results["dataset"] = "ml-1m"
            results["seq_csv"] = os.path.abspath(args.seq_csv)
            results["max_item_id"] = args.max_items
            with open(res_path, "w") as f:
                json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
