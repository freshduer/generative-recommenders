#!/usr/bin/env python3
"""Offline build global Layer-0 item K/V table (RcLLM candidate-item pool for HSTU)."""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import fbgemm_gpu  # noqa: F401

from generative_recommenders.research.inference.global_item_kv import (
    build_layer0_kv_table,
)
from scripts.kv_cache.model_utils import load_hstu_from_gin


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gin-config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--canonical-position", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, desc = load_hstu_from_gin(args.gin_config, args.checkpoint, device)
    if args.checkpoint:
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint — random init (smoke only)")

    table = build_layer0_kv_table(
        model,
        batch_size=args.batch_size,
        canonical_position=args.canonical_position,
        device=device,
    )
    table.save(args.output_dir)

    report = {
        "output_dir": args.output_dir,
        "model_desc": desc,
        "num_items": table.metadata.num_items,
        "kv_cache_mode": table.metadata.kv_cache_mode,
        "memory_mb": table.memory_bytes() / (1024 * 1024),
    }
    with open(os.path.join(args.output_dir, "build_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
