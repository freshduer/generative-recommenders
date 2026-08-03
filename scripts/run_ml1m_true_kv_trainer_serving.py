#!/usr/bin/env python3
"""
MovieLens-1M Trainer + Serving dual-model true-KV protocol.

Same story as run_kuairand_true_kv_trainer_serving.py:
  Trainer continues dense+emb updates; Serving pins dense and only syncs item emb.
  True KV / oracle measured on Serving. User sequences are split into visits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

_ml_path = os.path.join(REPO_ROOT, "scripts", "run_ml1m_true_kv_stationary.py")
_ml_spec = importlib.util.spec_from_file_location("ml1m_truekv", _ml_path)
assert _ml_spec and _ml_spec.loader
_ml = importlib.util.module_from_spec(_ml_spec)
_ml_spec.loader.exec_module(_ml)

_ts_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_trainer_serving.py")
_ts_spec = importlib.util.spec_from_file_location("kr_truekv_dual", _ts_path)
assert _ts_spec and _ts_spec.loader
_ts = importlib.util.module_from_spec(_ts_spec)
_ts_spec.loader.exec_module(_ts)

DEFAULT_SEQ_CSV = _ml.DEFAULT_SEQ_CSV
DEFAULT_CKPT = _ml.DEFAULT_CKPT
ML1M_MAX_ITEM_ID = _ml.ML1M_MAX_ITEM_ID


def main() -> None:
    p = argparse.ArgumentParser(
        description="ML-1M Trainer+Serving dual-model true KV (visit-split sequences)."
    )
    p.add_argument("--seq-csv", default=DEFAULT_SEQ_CSV)
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/ml1m_true_kv_trainer_serving_v20x10",
    )
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument("--max-users", type=int, default=0, help="0=all users")
    p.add_argument("--max-items", type=int, default=ML1M_MAX_ITEM_ID)
    p.add_argument("--min-item-freq", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--visit-len", type=int, default=20)
    p.add_argument("--n-visits", type=int, default=10)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=16)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--dense-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--rebuild-every", type=int, default=2)
    p.add_argument("--sanity-cos-threshold", type=float, default=0.995)
    p.add_argument("--immutability-atol", type=float, default=1e-5)
    p.add_argument("--expected-ckpt-md5", default="")
    args = p.parse_args()

    if not os.path.isfile(args.seq_csv):
        raise SystemExit(f"seq csv not found: {args.seq_csv}")

    _ts.load_stationary_protocol = (
        lambda log_paths, max_users, max_items, min_item_freq, max_seq_len,
        visit_len, n_visits, n_probe, prefixes_per_user, min_probe_tokens:
        _ml.load_ml1m_stationary_protocol(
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
    _ts.safe_load_checkpoint = _ml.safe_load_checkpoint_ml1m

    argv = [
        "run_kuairand_true_kv_trainer_serving.py",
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
        "--dense-lr",
        str(args.dense_lr),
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
        _ts.main()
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
