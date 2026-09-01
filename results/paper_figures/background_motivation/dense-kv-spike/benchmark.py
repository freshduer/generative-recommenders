#!/usr/bin/env python3
"""Measure cold full-prefill and warm KV-append request latency."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import bench_cropped_kv_latency as bench


def main() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("dense-KV latency benchmark requires CUDA")
    device = torch.device(args.device)
    model = bench.build_hstu(
        num_items=4096,
        max_seq=max(args.length, 10240),
        dim=bench.DIM,
        n_blocks=bench.BLOCKS,
        dropout=0.0,
    ).to(device)
    model.eval()
    layers = bench.attention_layers(model)

    full_ms = bench.measure_full(
        layers, args.length, device=device, batch=args.batch_size
    )
    torch.cuda.empty_cache()
    append_ms = bench.measure_append(
        layers, args.length, device=device, batch=args.batch_size
    )
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "sequence_length": args.length,
        "batch_size": args.batch_size,
        "dim": bench.DIM,
        "blocks": bench.BLOCKS,
        "repeats": bench.REPEATS,
        "warmup": bench.WARMUP,
        "unit": "ms per request",
        "full_prefill_ms": full_ms,
        "kv_append_ms": append_ms,
        "ratio": full_ms / append_ms,
        "protocol": {
            "full_prefill": "real HSTU layers, UVQK + LxL attention + output",
            "kv_append": "same layers, one-token UVQK + 1xL attention to cached K/V",
            "statistic": "median CUDA event time after warmup",
        },
    }
    out = os.path.join(HERE, "benchmark.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2), flush=True)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
