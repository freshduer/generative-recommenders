#!/usr/bin/env python3
"""Measure batched prefill throughput and a cropped-window full prefill."""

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

SPIKE_BENCH = os.path.join(HERE, "..", "dense-kv-spike", "benchmark.json")


def _measure_full(layers, length: int, batch: int, device: torch.device) -> float:
    return bench.measure_full(layers, length, device=device, batch=batch)


def main() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--crop-length", type=int, default=1024)
    parser.add_argument("--warm-batches", default="8,16")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("mitigation benchmark requires CUDA")
    device = torch.device(args.device)
    model = bench.build_hstu(
        num_items=4096,
        max_seq=max(args.length, args.crop_length, 10240),
        dim=bench.DIM,
        n_blocks=bench.BLOCKS,
        dropout=0.0,
    ).to(device)
    model.eval()
    layers = bench.attention_layers(model)

    online = {}
    if os.path.isfile(SPIKE_BENCH):
        with open(SPIKE_BENCH) as handle:
            online = json.load(handle)

    warm_rows = []
    for batch_text in args.warm_batches.split(","):
        batch = int(batch_text.strip())
        if batch < 1:
            continue
        try:
            full_ms = _measure_full(layers, args.length, batch, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"L={args.length} batch={batch} OOM, skip", flush=True)
            continue
        per_user = full_ms / batch
        warm_rows.append(
            {
                "batch_size": batch,
                "batch_ms": full_ms,
                "ms_per_user": per_user,
                "users_per_sec": 1000.0 / per_user,
            }
        )
        print(
            f"warm L={args.length} batch={batch} "
            f"batch_ms={full_ms:.3f} per_user={per_user:.3f}ms",
            flush=True,
        )
        torch.cuda.empty_cache()

    crop_full = _measure_full(layers, args.crop_length, 1, device)
    torch.cuda.empty_cache()
    crop_append = bench.measure_append(
        layers, args.crop_length, device=device, batch=1
    )
    print(
        f"crop L={args.crop_length} full={crop_full:.3f}ms "
        f"append={crop_append:.3f}ms",
        flush=True,
    )

    best = min(warm_rows, key=lambda row: row["ms_per_user"]) if warm_rows else None
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "sequence_length": args.length,
        "dim": bench.DIM,
        "blocks": bench.BLOCKS,
        "repeats": bench.REPEATS,
        "warmup": bench.WARMUP,
        "online": {
            "full_prefill_ms": float(online.get("full_prefill_ms", 0.0)),
            "kv_append_ms": float(online.get("kv_append_ms", 0.0)),
            "source": os.path.relpath(SPIKE_BENCH, REPO) if online else None,
        },
        "warming": {
            "rows": warm_rows,
            "chosen": best,
        },
        "crop": {
            "sequence_length": args.crop_length,
            "full_prefill_ms": crop_full,
            "kv_append_ms": crop_append,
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
