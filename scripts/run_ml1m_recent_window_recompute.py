#!/usr/bin/env python3
"""MovieLens-1M recent-window suffix recompute eval (Trainer+Serving)."""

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

_rw_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_recent_window_recompute.py")
_rw_spec = importlib.util.spec_from_file_location("kr_window", _rw_path)
assert _rw_spec and _rw_spec.loader
_rw = importlib.util.module_from_spec(_rw_spec)
_rw_spec.loader.exec_module(_rw)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq-csv", default=_ml.DEFAULT_SEQ_CSV)
    p.add_argument    (
        "--output-dir",
        default="results/freshness_sidecar/ml1m_recent_window_recompute_v3",
    )
    p.add_argument("--checkpoint", default=_ml.DEFAULT_CKPT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--visit-len", type=int, default=20)
    p.add_argument("--n-visits", type=int, default=10)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--dense-lr", type=float, default=1e-5)
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--windows", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    p.add_argument("--sanity-cos-threshold", type=float, default=0.995)
    args = p.parse_args()

    _rw.load_stationary_protocol = (
        lambda log_paths, max_users, max_items, min_item_freq, max_seq_len,
        visit_len, n_visits, n_probe, prefixes_per_user, min_probe_tokens:
        _ml.load_ml1m_stationary_protocol(
            log_paths, max_users, max_items, min_item_freq, max_seq_len,
            visit_len, n_visits, n_probe, prefixes_per_user, min_probe_tokens,
        )
    )
    _rw.safe_load_checkpoint = _ml.safe_load_checkpoint_ml1m

    argv = [
        "run_kuairand_recent_window_recompute.py",
        "--log-paths", args.seq_csv,
        "--output-dir", args.output_dir,
        "--checkpoint", args.checkpoint,
        "--device", args.device,
        "--seed", str(args.seed),
        "--max-users", str(10**9),
        "--max-items", str(_ml.ML1M_MAX_ITEM_ID),
        "--min-item-freq", "1",
        "--max-seq-len", str(args.max_seq_len),
        "--visit-len", str(args.visit_len),
        "--n-visits", str(args.n_visits),
        "--n-probe", str(args.n_probe),
        "--min-probe-tokens", str(args.min_probe_tokens),
        "--prefixes-per-user", str(args.prefixes_per_user),
        "--batch-size", str(args.batch_size),
        "--num-negatives", str(args.num_negatives),
        "--emb-lr", str(args.emb_lr),
        "--dense-lr", str(args.dense_lr),
        "--weight-decay", "0.0",
        "--burn-in-steps", str(args.burn_in_steps),
        "--gap", str(args.gap),
        "--windows", *[str(w) for w in args.windows],
        "--sanity-cos-threshold", str(args.sanity_cos_threshold),
        "--expected-ckpt-md5", "",
    ]
    old = sys.argv
    try:
        sys.argv = argv
        _rw.main()
    finally:
        sys.argv = old
        rp = os.path.join(args.output_dir, "results.json")
        if os.path.isfile(rp):
            with open(rp) as f:
                r = json.load(f)
            r["dataset"] = "ml-1m"
            with open(rp, "w") as f:
                json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
