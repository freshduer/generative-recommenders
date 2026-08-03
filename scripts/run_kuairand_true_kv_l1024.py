#!/usr/bin/env python3
"""
Long-seq true-KV drift curve (KuaiRand), after L=1024 checkpoint is ready.

Default protocol: visit_len=32 × n_visits=32 = 1024 (no left-truncation).
Reuses dual Trainer+Serving path from run_kuairand_true_kv_trainer_serving.py
with NDCG metrics appended.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

_ts_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_trainer_serving.py")
_spec = importlib.util.spec_from_file_location("kr_dual", _ts_path)
assert _spec and _spec.loader
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_l1024/checkpoint_best.pt",
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_true_kv_l1024_v32x32",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--visit-len", type=int, default=32)
    p.add_argument("--n-visits", type=int, default=32)
    p.add_argument("--min-probe-tokens", type=int, default=1025)
    p.add_argument("--n-probe", type=int, default=32)
    p.add_argument("--prefixes-per-user", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-negatives", type=int, default=1024)
    p.add_argument("--burn-in-steps", type=int, default=800)
    p.add_argument("--gap", type=int, default=200)
    p.add_argument("--seed", type=int, default=20260728)
    args, unknown = p.parse_known_args()

    assert args.max_seq_len == args.visit_len * args.n_visits

    argv = [
        "run_kuairand_true_kv_trainer_serving.py",
        "--checkpoint", args.checkpoint,
        "--output-dir", args.output_dir,
        "--device", args.device,
        "--seed", str(args.seed),
        "--max-seq-len", str(args.max_seq_len),
        "--visit-len", str(args.visit_len),
        "--n-visits", str(args.n_visits),
        "--min-probe-tokens", str(args.min_probe_tokens),
        "--n-probe", str(args.n_probe),
        "--prefixes-per-user", str(args.prefixes_per_user),
        "--batch-size", str(args.batch_size),
        "--num-negatives", str(args.num_negatives),
        "--burn-in-steps", str(args.burn_in_steps),
        "--gap", str(args.gap),
        "--expected-ckpt-md5", "",
        *unknown,
    ]
    old = sys.argv
    try:
        sys.argv = argv
        _ts.main()
    finally:
        sys.argv = old


if __name__ == "__main__":
    main()
