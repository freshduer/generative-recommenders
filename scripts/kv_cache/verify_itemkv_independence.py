#!/usr/bin/env python3
"""Verify ItemKV Layer-0 K is position-independent (cosine > threshold)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn.functional as F
from generative_recommenders.research.modeling.sequential.hstu import (
    RelativePositionalBias,
    SequentialTransductionUnitJagged,
)


def _extract_k(
    layer: SequentialTransductionUnitJagged,
    full_x: torch.Tensor,
    content_x: torch.Tensor,
) -> torch.Tensor:
    u, v, q, k = layer._compute_uvqk(
        x=full_x.unsqueeze(0),
        x_content=content_x.unsqueeze(0),
        kv_cache_mode="itemkv",
    )
    del u, v, q
    return k.squeeze(0)


def run_verify(
    embedding_dim: int = 50,
    seq_len: int = 128,
    positions: List[int] | None = None,
    num_samples: int = 100,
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
    ).to(device)
    layer.eval()

    pos_emb = torch.nn.Embedding(seq_len, embedding_dim, device=device)
    torch.nn.init.normal_(pos_emb.weight, mean=0.0, std=math.sqrt(1.0 / embedding_dim))

    cosines: List[float] = []
    for _ in range(num_samples):
        e = torch.randn(embedding_dim, device=device)
        k_by_pos: Dict[int, torch.Tensor] = {}
        for pos in positions:
            pos_idx = torch.tensor([pos], device=device)
            content = e * math.sqrt(embedding_dim)
            full = content + pos_emb(pos_idx).squeeze(0)
            k_by_pos[pos] = _extract_k(layer, full, content)

        for i, pi in enumerate(positions):
            for pj in positions[i + 1 :]:
                cosines.append(
                    float(
                        F.cosine_similarity(
                            k_by_pos[pi].unsqueeze(0), k_by_pos[pj].unsqueeze(0)
                        ).item()
                    )
                )

    mean_cos = sum(cosines) / len(cosines)
    passed = mean_cos > cosine_threshold
    return {
        "status": "pass" if passed else "fail",
        "pass": passed,
        "cosine_threshold": cosine_threshold,
        "pairwise_cosine_mean": mean_cos,
        "pairwise_cosine_min": min(cosines),
        "pairwise_cosine_max": max(cosines),
        "num_samples": num_samples,
        "positions": positions,
        "hostname": os.uname().nodename,
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="results/itemkv_ab/itemkv_independence.json",
    )
    parser.add_argument("--cosine-threshold", type=float, default=0.99)
    args = parser.parse_args()

    report = run_verify(cosine_threshold=args.cosine_threshold)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
