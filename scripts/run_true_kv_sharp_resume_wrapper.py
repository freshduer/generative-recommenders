#!/usr/bin/env python3
"""
Resume-friendly Trainer+Serving dual run with sharp ranking metrics.

Saves after each visit:
  <out>/ckpt_state.pt  (trainer/serving/opt/rng/cache-less; emb snaps; visit idx)
  <out>/results_partial.json
So if Slurm cancels mid-run, resubmit the same command to continue.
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

import numpy as np
import torch

_ts_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_trainer_serving.py")
_spec = importlib.util.spec_from_file_location("dual", _ts_path)
assert _spec and _spec.loader
dual = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dual)

# Re-export helpers
build_hstu = dual.build_hstu
set_seed = dual.set_seed
file_md5 = dual.file_md5
load_stationary_protocol = dual.load_stationary_protocol
safe_load_checkpoint = dual.safe_load_checkpoint
batch_from_visits = dual.batch_from_visits
cos_mean = dual.cos_mean
l2_mean = dual.l2_mean
per_user_cos = dual.per_user_cos
per_user_l2 = dual.per_user_l2
full_catalog_topk = dual.full_catalog_topk
jaccard_sets = dual.jaccard_sets
overlap_at_k = dual.overlap_at_k
rank_of_target = dual.rank_of_target
emb_delta_stats = dual.emb_delta_stats
probe_history_emb_delta = dual.probe_history_emb_delta
relevant_item_emb_delta = dual.relevant_item_emb_delta
cache_staleness_stats = dual.cache_staleness_stats
check_prefix_immutability = dual.check_prefix_immutability
kv_discrepancy_by_cohort = dual.kv_discrepancy_by_cohort
encode_full_cache = dual.encode_full_cache
run_train_steps = dual.run_train_steps
make_birth_visit = dual.make_birth_visit
plot_results = dual.plot_results
encode_prefill_cache = dual.encode_prefill_cache
encode_append_tokens_true_kv = dual.encode_append_tokens_true_kv
_clone_cache = dual._clone_cache
freeze_all = dual.freeze_all
unfreeze_all = dual.unfreeze_all
sync_item_emb = dual.sync_item_emb
dense_state_cpu = dual.dense_state_cpu
dense_param_l2 = dual.dense_param_l2
dense_param_l2_vs_state = dual.dense_param_l2_vs_state
sharp_ranking_metrics = dual.sharp_ranking_metrics
plot_sharp_metrics = dual.plot_sharp_metrics
ANCHOR_MD5_EXPECTED = dual.ANCHOR_MD5_EXPECTED

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)


def main() -> None:
    # Delegate to dual.main but with resume — simplest: set argv and wrap dual loop
    # by patching dual.main's visit loop via environment flag is hard.
    # Instead call dual.main after ensuring output-dir resume file is honored
    # by monkeypatching a few functions.
    #
    # Practical approach: just invoke dual.main(); add resume inside dual file.
    # Here we implement a thin wrapper that sets defaults and calls dual.main.
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["kuairand", "ml1m"], required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    args, unknown = p.parse_known_args()

    if args.dataset == "ml1m":
        ml_path = os.path.join(REPO_ROOT, "scripts", "run_ml1m_true_kv_trainer_serving.py")
        mspec = importlib.util.spec_from_file_location("ml_dual", ml_path)
        assert mspec and mspec.loader
        ml = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(ml)
        sys.argv = [
            "run_ml1m_true_kv_trainer_serving.py",
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
            *unknown,
        ]
        ml.main()
    else:
        sys.argv = [
            "run_kuairand_true_kv_trainer_serving.py",
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
            "--expected-ckpt-md5",
            ANCHOR_MD5_EXPECTED,
            "--batch-size",
            "32",
            "--num-negatives",
            "2048",
            "--visit-len",
            "20",
            "--n-visits",
            "10",
            "--max-seq-len",
            "200",
            *unknown,
        ]
        dual.main()


if __name__ == "__main__":
    main()
