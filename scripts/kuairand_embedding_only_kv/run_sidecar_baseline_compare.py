#!/usr/bin/env python3
"""Train deployable non-attention sidecar baselines on the shared walk."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch

from run_seqcsv_visit_angle_sidecar_v2 import (  # noqa: E402
    _batch_from_cache,
    load_walk_cache,
    merge_ranking,
)
from run_visit_angle import json_dump  # noqa: E402
from run_visit_angle_sidecar import apply_sidecar, sidecar_ranking  # noqa: E402
from sidecar import (  # noqa: E402
    FeatureMLPSidecar,
    PooledSidecar,
    TransitionBatch,
    apply_correction,
    model_forward,
    train_sidecar,
)

BASELINES = {
    "uniform_pool": lambda dim: PooledSidecar(dim, "uniform", hidden=128),
    "fixed_decay": lambda dim: PooledSidecar(dim, "decay", hidden=128),
    "feature_mlp": lambda dim: FeatureMLPSidecar(dim, hidden=256),
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--from-cache", required=True)
    result.add_argument("--serving-summary", required=True)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--train-visit-end", type=int, default=160)
    result.add_argument("--epochs", type=int, default=30)
    result.add_argument("--batch-size", type=int, default=64)
    result.add_argument("--lr", type=float, default=1e-3)
    result.add_argument("--ndcg-k", type=int, default=50)
    result.add_argument("--warmup", type=int, default=10)
    result.add_argument("--repeats", type=int, default=50)
    result.add_argument("--seed", type=int, default=20260818)
    return result


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def single_gpu_batch(
    data: TransitionBatch, index: int, device: torch.device
) -> TransitionBatch:
    row = data.index(torch.tensor([index], dtype=torch.long))
    for field in row.__dataclass_fields__:
        setattr(row, field, getattr(row, field).to(device))
    return row


def measure_model(
    model: torch.nn.Module,
    data: TransitionBatch,
    index: int,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> float:
    row = single_gpu_batch(data, index, device)
    indices = torch.tensor([0], dtype=torch.long, device=device)

    @torch.inference_mode()
    def forward() -> torch.Tensor:
        residual = model_forward(model, row, indices, device)
        return apply_correction(row.u_stale, residual)

    for _ in range(warmup):
        forward()
    synchronize(device)
    values: List[float] = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        forward()
        synchronize(device)
        values.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(values))


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    fields = (
        "stale_angle_deg",
        "sidecar_angle_deg",
        "stale_fidelity_ndcg50",
        "sidecar_fidelity_ndcg50",
        "stale_sampled_ndcg50",
        "sidecar_sampled_ndcg50",
        "stale_ndcg50",
        "sidecar_ndcg50",
        "oracle_sampled_ndcg50",
        "oracle_ndcg50",
    )

    def means(selected: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        return {
            field: float(np.mean([float(row[field]) for row in selected]))
            for field in fields
        }

    grouped: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["visit"])].append(row)
    return {
        "overall": means(rows),
        "early_1_50": means([row for row in rows if int(row["visit"]) <= 50]),
        "by_visit": {
            str(visit): means(grouped[visit]) for visit in sorted(grouped)
        },
    }


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cache = load_walk_cache(args.from_cache)
    train_data = _batch_from_cache(cache["train_data"])
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial_table = cache["initial_table"]
    del cache
    train_idx = torch.where(
        train_data.interaction_indices <= args.train_visit_end
    )[0]
    val_idx = torch.where(
        train_data.interaction_indices > args.train_visit_end
    )[0]
    dim = int(train_data.u_stale.shape[-1])
    visit200 = torch.where(eval_data.interaction_indices == 200)[0]
    latency_index = int(visit200[0])
    results: Dict[str, Any] = {}

    for name, constructor in BASELINES.items():
        print(f"=== train baseline: {name} ===", flush=True)
        model, report = train_sidecar(
            constructor(dim),
            train_data,
            train_idx,
            val_idx,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        eval_rows, corrected = apply_sidecar(model, eval_data, device)
        print(f"=== rank baseline: {name} ===", flush=True)
        merge_ranking(
            eval_rows,
            eval_rank,
            sidecar_ranking(
                corrected=corrected,
                eval_data=eval_data,
                rank_payloads=eval_rank,
                sparse_log=sparse_log,
                initial_table=initial_table,
                device=device,
                ndcg_k=args.ndcg_k,
                isolated_users=False,
            ),
        )
        latency_ms = measure_model(
            model,
            eval_data,
            latency_index,
            device,
            args.warmup,
            args.repeats,
        )
        results[name] = {
            "model": model.__class__.__name__,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "pure_gpu_ms": latency_ms,
            "report": report,
            "quality": summarize(eval_rows),
        }
        print(
            f"{name}: params={results[name]['parameters']} "
            f"gpu={latency_ms:.4f}ms "
            f"fid@200={results[name]['quality']['by_visit']['200']['sidecar_fidelity_ndcg50']:.4f}",
            flush=True,
        )
        del model, corrected, eval_rows
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(args.serving_summary) as handle:
        serving = json.load(handle)
    v2_quality = serving["quality"]
    results["attention_v2"] = {
        "model": "RecencyDeltaAttentionV2",
        "parameters": 43663,
        "pure_gpu_ms": float(
            serving.get("optimized_projection", {}).get(
                "sidecar_optimized_ms",
                serving["projection"]["methods"]["sidecar_v2"]["sidecar_ms"],
            )
        ),
        "quality": {
            "overall": {
                "sidecar_angle_deg": float(v2_quality["overall"]["angle_deg"]),
                "sidecar_fidelity_ndcg50": float(
                    v2_quality["overall"]["fidelity_ndcg50"]
                ),
                "sidecar_sampled_ndcg50": float(
                    v2_quality["overall"]["sampled_ndcg50"]
                ),
                "sidecar_ndcg50": float(v2_quality["overall"]["ndcg50"]),
            },
            "early_1_50": {
                field: float(
                    np.mean(
                        [
                            float(v2_quality["by_visit"][str(visit)][source])
                            for visit in range(1, 51)
                        ]
                    )
                )
                for field, source in (
                    ("sidecar_angle_deg", "angle_deg"),
                    ("sidecar_fidelity_ndcg50", "fidelity_ndcg50"),
                    ("sidecar_sampled_ndcg50", "sampled_ndcg50"),
                    ("sidecar_ndcg50", "ndcg50"),
                )
            },
            "by_visit": {
                visit: {
                    "sidecar_angle_deg": float(row["angle_deg"]),
                    "sidecar_fidelity_ndcg50": float(row["fidelity_ndcg50"]),
                    "sidecar_sampled_ndcg50": float(row["sampled_ndcg50"]),
                    "sidecar_ndcg50": float(row["ndcg50"]),
                }
                for visit, row in v2_quality["by_visit"].items()
            },
        },
    }
    summary = {
        "dataset": "kuairand27k",
        "protocol": {
            "online_inputs_only": True,
            "oracle_training_and_offline_evaluation_only": True,
            "train_visit_end": args.train_visit_end,
            "eval_rows": len(eval_data),
        },
        "baselines": results,
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps({"output": args.output_dir, "models": list(results)}, indent=2))


if __name__ == "__main__":
    main()
