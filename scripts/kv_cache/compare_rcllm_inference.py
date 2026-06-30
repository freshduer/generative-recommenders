#!/usr/bin/env python3
"""
Inference accuracy: baseline full encode vs RcLLM (global item KV table) encode.

Writes results/kcllm_ab/INFERENCE_ACCURACY_COMPARISON.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import fbgemm_gpu  # noqa: F401

from generative_recommenders.research.data.eval import (
    _avg,
    eval_metrics_v2_from_tensors,
    get_eval_state,
)
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.inference.global_item_kv import (
    RcLLMInferenceModule,
    build_all_layer_kv_tables,
    build_layer0_kv_table,
)
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.trainer.data_loader import create_data_loader
from scripts.kv_cache.model_utils import find_latest_checkpoint, load_hstu_from_gin


def _base_model(model: torch.nn.Module) -> torch.nn.Module:
    return model._model if hasattr(model, "_model") else model


def _run_eval(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    max_iters: Optional[int] = None,
) -> Dict[str, float]:
    base = _base_model(model)
    _, eval_loader = create_data_loader(
        dataset.eval_dataset,
        batch_size=128,
        world_size=1,
        rank=0,
        shuffle=False,
        drop_last=False,
    )
    negatives_sampler = LocalNegativesSampler(
        num_items=dataset.max_item_id,
        item_emb=base._embedding_module._item_emb,
        all_item_ids=dataset.all_item_ids,
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)

    eval_state = get_eval_state(
        model=model,
        all_item_ids=dataset.all_item_ids,
        negatives_sampler=negatives_sampler,
        top_k_module_fn=lambda item_embeddings, item_ids: get_top_k_module(
            top_k_method="MIPSBruteForceTopK",
            model=base,
            item_embeddings=item_embeddings,
            item_ids=item_ids,
        ),
        device=device,
    )

    eval_dict_all = None
    for eval_iter, row in enumerate(eval_loader):
        seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
            row, device=device, max_output_length=11
        )
        eval_dict = eval_metrics_v2_from_tensors(
            eval_state,
            model,
            seq_features,
            target_ids=target_ids,
            target_ratings=target_ratings,
        )
        if eval_dict_all is None:
            eval_dict_all = {k: [] for k in eval_dict}
        for k, v in eval_dict.items():
            eval_dict_all[k] = eval_dict_all[k] + [v]
        if max_iters is not None and (eval_iter + 1) >= max_iters:
            break

    assert eval_dict_all is not None
    for k, v in eval_dict_all.items():
        eval_dict_all[k] = torch.cat(v, dim=-1)

    return {
        "hr@10": float(_avg(eval_dict_all["hr@10"], world_size=1)),
        "hr@50": float(_avg(eval_dict_all["hr@50"], world_size=1)),
        "ndcg@10": float(_avg(eval_dict_all["ndcg@10"], world_size=1)),
        "ndcg@50": float(_avg(eval_dict_all["ndcg@50"], world_size=1)),
        "mrr": float(_avg(eval_dict_all["mrr"], world_size=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-gin",
        default="configs/ml-1m/hstu-baseline-final.gin",
    )
    parser.add_argument(
        "--rcllm-gin",
        default="configs/ml-1m/hstu-rcllm-alllayers-final.gin",
    )
    parser.add_argument(
        "--rcllm-ckpt-hint",
        default="itemkv-alllayers",
        help="Checkpoint path substring for RcLLM model (default: all-layers itemkv).",
    )
    parser.add_argument("--baseline-ckpt", default=None)
    parser.add_argument("--rcllm-ckpt", default=None)
    parser.add_argument("--results-dir", default="results/rcllm_ab")
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_dir, exist_ok=True)

    baseline_ckpt = args.baseline_ckpt or find_latest_checkpoint(
        "ad0.0_DotProduct_local",
        exclude_substrings=["itemkv", "strong_bias", "rope", "delta_k"],
    )
    rcllm_ckpt = args.rcllm_ckpt or find_latest_checkpoint(args.rcllm_ckpt_hint)
    if not baseline_ckpt:
        raise FileNotFoundError("No baseline checkpoint under ckpts/ (hint *DotProduct_local*)")
    if not rcllm_ckpt:
        raise FileNotFoundError("No RcLLM/itemkv checkpoint under ckpts/ (hint *itemkv*)")

    dataset = get_reco_dataset("ml-1m", max_sequence_length=200, chronological=True)

    baseline, _ = load_hstu_from_gin(args.baseline_gin, baseline_ckpt, device)
    baseline.eval()

    rcllm, _ = load_hstu_from_gin(args.rcllm_gin, rcllm_ckpt, device)
    rcllm.eval()

    if getattr(rcllm, "_kv_cache_all_layers", False):
        tables = build_all_layer_kv_tables(rcllm, batch_size=512, device=device)
        table_dir = os.path.join(args.results_dir, "global_item_kv_all_layers")
        for i, t in enumerate(tables):
            if t is not None:
                t.save(os.path.join(table_dir, f"layer{i}"))
        table_memory_mb = sum(
            t.memory_bytes() for t in tables if t is not None
        ) / (1024 * 1024)
    else:
        table = build_layer0_kv_table(rcllm, batch_size=512, device=device)
        tables = table
        table_dir = os.path.join(args.results_dir, "global_item_kv")
        table.save(table_dir)
        table_memory_mb = table.memory_bytes() / (1024 * 1024)

    rcllm_wrapper = RcLLMInferenceModule(rcllm, tables).to(device)
    rcllm_wrapper.eval()

    print(f"Baseline ckpt: {baseline_ckpt}")
    print(f"RcLLM ckpt: {rcllm_ckpt}")

    m_baseline = _run_eval(baseline, dataset, device, args.eval_iters)
    m_rcllm_full = _run_eval(rcllm, dataset, device, args.eval_iters)
    m_rcllm_cache = _run_eval(rcllm_wrapper, dataset, device, args.eval_iters)

    report: Dict[str, Any] = {
        "job_id": args.job_id,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_ckpt": baseline_ckpt,
        "rcllm_ckpt": rcllm_ckpt,
        "table_dir": table_dir,
        "table_memory_mb": table_memory_mb,
        "metrics": {
            "baseline_full": m_baseline,
            "rcllm_full": m_rcllm_full,
            "rcllm_global_kv": m_rcllm_cache,
        },
        "delta": {
            "rcllm_full_vs_baseline_hr10": m_rcllm_full["hr@10"] - m_baseline["hr@10"],
            "rcllm_cache_vs_full_hr10": m_rcllm_cache["hr@10"] - m_rcllm_full["hr@10"],
        },
    }

    json_path = os.path.join(args.results_dir, "inference_comparison.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    md_path = os.path.join(args.results_dir, "INFERENCE_ACCURACY_COMPARISON.md")
    lines = [
        "# RcLLM Inference Accuracy vs Baseline",
        "",
        f"- Job: {args.job_id}",
        f"- Time: {report['time']}",
        f"- Baseline ckpt: `{baseline_ckpt}`",
        f"- RcLLM ckpt: `{rcllm_ckpt}`",
        f"- Global KV table: `{table_dir}` ({report['table_memory_mb']:.2f} MB)",
        "",
        "## Metrics (full eval)"
        "",
        "| Path | HR@10 | HR@50 | NDCG@10 | NDCG@50 | MRR |",
        "|------|-------|-------|---------|---------|-----|",
    ]
    for name, m in report["metrics"].items():
        lines.append(
            f"| {name} | {m['hr@10']:.4f} | {m['hr@50']:.4f} | "
            f"{m['ndcg@10']:.4f} | {m['ndcg@50']:.4f} | {m['mrr']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Deltas",
            "",
            f"- RcLLM full vs baseline ΔHR@10: **{report['delta']['rcllm_full_vs_baseline_hr10']:+.4f}**",
            f"- RcLLM global-KV vs RcLLM full ΔHR@10: **{report['delta']['rcllm_cache_vs_full_hr10']:+.4f}**",
            "",
            "## Go/No-Go",
            "",
        ]
    )
    d = report["delta"]["rcllm_full_vs_baseline_hr10"]
    cache_d = abs(report["delta"]["rcllm_cache_vs_full_hr10"])
    go = d >= -0.01 and cache_d < 1e-4
    lines.append(
        f"**{'GO' if go else 'NO-GO'}** — model ΔHR@10≥-1%; global-KV path matches full encode."
    )
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps(report, indent=2))
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
