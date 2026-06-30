#!/usr/bin/env python3
"""
RcLLM-style HSTU smoke tests:
  1) Build global item K/V table
  2) Verify gather matches fresh Layer-0 K across positions (itemkv)
  3) Verify RoPE position alignment helper
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn.functional as F

from generative_recommenders.research.inference.global_item_kv import (
    build_layer0_kv_table,
    table_k_consistency_report,
)
from generative_recommenders.research.inference.position_align import realign_rope_kv
from generative_recommenders.research.inference.selective_recompute import (
    heavy_hitter_mask,
)
from generative_recommenders.research.modeling.sequential.hstu import (
    RelativePositionalBias,
    SequentialTransductionUnitJagged,
)
from generative_recommenders.research.modeling.sequential.rope import apply_rotary_emb
from scripts.kv_cache.model_utils import load_hstu_from_gin


def _test_rope_realign(device: torch.device) -> dict:
    layer = SequentialTransductionUnitJagged(
        embedding_dim=50,
        linear_hidden_dim=50,
        attention_dim=50,
        dropout_ratio=0.0,
        attn_dropout_ratio=0.0,
        num_heads=1,
        linear_activation="silu",
        relative_attention_bias_module=RelativePositionalBias(max_seq_len=128),
        normalization="rel_bias",
        linear_config="uvqk",
        kv_cache_mode="rope",
    ).to(device)
    layer.eval()

    content = torch.randn(50, device=device)
    from_pos = 3
    to_pos = 17
    k_from = apply_rotary_emb(
        content.unsqueeze(0),
        torch.tensor([from_pos], device=device),
        num_heads=1,
        head_dim=50,
    ).squeeze(0)
    k_target = apply_rotary_emb(
        content.unsqueeze(0),
        torch.tensor([to_pos], device=device),
        num_heads=1,
        head_dim=50,
    ).squeeze(0)
    k_realigned = realign_rope_kv(
        k_from.unsqueeze(0),
        torch.tensor([from_pos], device=device),
        torch.tensor([to_pos], device=device),
        num_heads=1,
        head_dim=50,
    ).squeeze(0)
    cos = float(F.cosine_similarity(k_target.unsqueeze(0), k_realigned.unsqueeze(0)).item())
    return {"rope_realign_cosine": cos, "pass": cos > 0.999}


def _test_heavy_hitter() -> dict:
    attn = torch.tensor([[0.01, 0.5, 0.1, 0.39]], dtype=torch.float32)
    mask = heavy_hitter_mask(attn, recompute_ratio=0.5, min_tokens=1)
    idx = mask.nonzero(as_tuple=True)[1].tolist()
    return {"heavy_hitter_indices": idx, "pass": 1 in idx}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gin-config", default="configs/ml-1m/hstu-itemkv-final.gin")
    parser.add_argument("--output", default="results/global_item_kv/smoke_report.json")
    parser.add_argument("--positions", default="0,10,50,100")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    positions = [int(x) for x in args.positions.split(",")]

    report: dict = {"device": str(device), "gin_config": args.gin_config}

    report["rope_realign"] = _test_rope_realign(device)
    report["heavy_hitter"] = _test_heavy_hitter()

    model, _ = load_hstu_from_gin(args.gin_config, checkpoint=None, device=device)
    table = build_layer0_kv_table(model, batch_size=256, device=device)

    sample_ids = torch.randint(1, table.metadata.num_items, (8,), device=device)
    pos_tensor = torch.tensor(positions, device=device)
    id_grid = sample_ids[:1].repeat(len(positions))
    consistency = table_k_consistency_report(
        model,
        table,
        item_ids=id_grid,
        positions=pos_tensor,
    )
    report["table_k_consistency"] = consistency
    report["table_k_consistency"]["pass"] = consistency["cosine_min"] > 0.99

    report["table_memory_mb"] = table.memory_bytes() / (1024 * 1024)
    report["pass"] = (
        report["rope_realign"]["pass"]
        and report["heavy_hitter"]["pass"]
        and report["table_k_consistency"]["pass"]
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
