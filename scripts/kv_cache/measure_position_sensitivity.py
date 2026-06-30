#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Phase 2: measure Layer-0 K sensitivity to sequence position (research HSTU STU)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import fbgemm_gpu  # noqa: F401
import torch.nn.functional as F
from generative_recommenders.research.modeling.sequential.hstu import (
    RelativePositionalBias,
    SequentialTransductionUnitJagged,
)


def _extract_layer0_k(
    layer: SequentialTransductionUnitJagged,
    token_vec: torch.Tensor,
) -> torch.Tensor:
    """K vector at a single token (D,) from Layer-0 uvqk projection."""
    normed = layer._norm_input(token_vec.unsqueeze(0))
    mm_out = torch.mm(normed, layer._uvqk)
    if layer._linear_activation == "silu":
        mm_out = F.silu(mm_out)
    splits = [
        layer._linear_dim * layer._num_heads,
        layer._linear_dim * layer._num_heads,
        layer._attention_dim * layer._num_heads,
        layer._attention_dim * layer._num_heads,
    ]
    _u, _v, _q, k = torch.split(mm_out, splits, dim=1)
    return k.squeeze(0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


def _l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm().item())


def _pair_stats(
    k_by_pos: Dict[int, torch.Tensor],
    positions: List[int],
) -> Dict[str, Any]:
    cosines: List[float] = []
    l2s: List[float] = []
    pairs: List[Dict[str, Any]] = []
    for i, pi in enumerate(positions):
        for pj in positions[i + 1 :]:
            c = _cosine(k_by_pos[pi], k_by_pos[pj])
            l2 = _l2(k_by_pos[pi], k_by_pos[pj])
            cosines.append(c)
            l2s.append(l2)
            pairs.append({"pos_i": pi, "pos_j": pj, "cosine": c, "l2": l2})
    return {
        "pairs": pairs,
        "cosine_mean": sum(cosines) / len(cosines) if cosines else 0.0,
        "cosine_std": (
            (sum((x - sum(cosines) / len(cosines)) ** 2 for x in cosines) / len(cosines))
            ** 0.5
            if cosines
            else 0.0
        ),
        "l2_mean": sum(l2s) / len(l2s) if l2s else 0.0,
        "l2_std": (
            (sum((x - sum(l2s) / len(l2s)) ** 2 for x in l2s) / len(l2s)) ** 0.5
            if l2s
            else 0.0
        ),
        "all_cosines": cosines,
    }


def run_measurement(
    num_samples: int = 100,
    seq_len: int = 128,
    positions: List[int] | None = None,
    embedding_dim: int = 50,
    cosine_threshold: float = 0.99,
) -> Dict[str, Any]:
    if positions is None:
        positions = [0, 10, 50, 100]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer = SequentialTransductionUnitJagged(
        embedding_dim=embedding_dim,
        linear_hidden_dim=embedding_dim,
        attention_dim=embedding_dim,
        dropout_ratio=0.0,
        attn_dropout_ratio=0.0,
        num_heads=1,
        linear_activation="silu",
        relative_attention_bias_module=RelativePositionalBias(max_seq_len=seq_len),
        normalization="rel_bias",
        linear_config="uvqk",
        concat_ua=False,
    ).to(device)
    layer.eval()

    pos_emb = torch.nn.Embedding(seq_len, embedding_dim, device=device)
    torch.nn.init.normal_(pos_emb.weight, mean=0.0, std=math.sqrt(1.0 / embedding_dim))

    with_pos_cosines: List[float] = []
    without_pos_cosines: List[float] = []
    per_sample_with: List[Dict[str, Any]] = []
    per_sample_without: List[Dict[str, Any]] = []

    t0 = time.time()
    for _ in range(num_samples):
        e = torch.randn(embedding_dim, device=device)

        k_with: Dict[int, torch.Tensor] = {}
        k_without: Dict[int, torch.Tensor] = {}
        for pos in positions:
            pos_idx = torch.tensor([pos], device=device)
            with_pos = e + pos_emb(pos_idx).squeeze(0)
            k_with[pos] = _extract_layer0_k(layer, with_pos)
            k_without[pos] = _extract_layer0_k(layer, e)

        stats_with = _pair_stats(k_with, positions)
        stats_without = _pair_stats(k_without, positions)
        with_pos_cosines.extend(stats_with["all_cosines"])
        without_pos_cosines.extend(stats_without["all_cosines"])
        per_sample_with.append(
            {"cosine_mean": stats_with["cosine_mean"], "l2_mean": stats_with["l2_mean"]}
        )
        per_sample_without.append(
            {
                "cosine_mean": stats_without["cosine_mean"],
                "l2_mean": stats_without["l2_mean"],
            }
        )

    def _agg(vals: List[float]) -> Dict[str, float]:
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        return {"mean": mean, "std": var**0.5, "min": min(vals), "max": max(vals)}

    with_agg = _agg(with_pos_cosines)
    without_agg = _agg(without_pos_cosines)

    # Conclusion uses WITH positional encoder (matches training setup).
    layer0_kv_position_independent = with_agg["mean"] > cosine_threshold

    return {
        "hostname": os.uname().nodename,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_samples": num_samples,
        "seq_len": seq_len,
        "positions": positions,
        "embedding_dim": embedding_dim,
        "cosine_threshold": cosine_threshold,
        "with_positional_encoder": {
            "pairwise_cosine": with_agg,
            "pairwise_l2": _agg(
                [p["l2_mean"] for p in per_sample_with]
            ),
            "per_sample_cosine_mean": _agg([p["cosine_mean"] for p in per_sample_with]),
        },
        "without_positional_encoder": {
            "pairwise_cosine": without_agg,
            "pairwise_l2": _agg(
                [p["l2_mean"] for p in per_sample_without]
            ),
            "per_sample_cosine_mean": _agg(
                [p["cosine_mean"] for p in per_sample_without]
            ),
        },
        "layer0_kv_position_independent": layer0_kv_position_independent,
        "conclusion": (
            "Layer-0 K is approximately position-independent for the same item embedding "
            if layer0_kv_position_independent
            else "Layer-0 K varies significantly with sequence position (positional encoding mixes into token input before uvqk)"
        ),
        "elapsed_seconds": time.time() - t0,
        "all_cosines_with_pos": with_pos_cosines,
    }


def _save_plot(report: Dict[str, Any], plot_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(report["all_cosines_with_pos"], bins=30, color="steelblue", edgecolor="white")
    axes[0].axvline(report["cosine_threshold"], color="red", linestyle="--", label="threshold")
    axes[0].set_title("With positional encoder")
    axes[0].set_xlabel("cosine similarity")
    axes[0].set_ylabel("count")
    axes[0].legend()

    wo = report["without_positional_encoder"]["pairwise_cosine"]
    axes[1].bar(
        ["with pos", "w/o pos"],
        [
            report["with_positional_encoder"]["pairwise_cosine"]["mean"],
            wo["mean"],
        ],
        color=["steelblue", "darkorange"],
    )
    axes[1].axhline(report["cosine_threshold"], color="red", linestyle="--")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Mean pairwise cosine")
    axes[1].set_ylabel("cosine")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="results/kv_cache_pipeline/phase2_position_sensitivity.json",
    )
    parser.add_argument(
        "--plot",
        default="results/kv_cache_pipeline/phase2_position_sensitivity.png",
    )
    parser.add_argument("--num-samples", type=int, default=100)
    args = parser.parse_args()

    report = run_measurement(num_samples=args.num_samples)
    # Drop large list from JSON (keep stats only).
    plot_cosines = report.pop("all_cosines_with_pos")
    report["_plot_cosines"] = plot_cosines

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({k: v for k, v in report.items() if k != "_plot_cosines"}, f, indent=2)

    report["all_cosines_with_pos"] = plot_cosines
    _save_plot(report, args.plot)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.plot}")
    print(f"layer0_kv_position_independent={report['layer0_kv_position_independent']}")
    print(report["conclusion"])


if __name__ == "__main__":
    main()
