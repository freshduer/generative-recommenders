#!/usr/bin/env python3
"""Compare dense (LLM-style tiles) vs skip (HSTU tile skip). Same math."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cpu_kernels.attention_tiled import backend_name, tiled_hstu_attn_dense
from cpu_kernels.prefill import set_cpu_threads


def skip_table(rows: List[Dict]) -> List[Dict]:
    out = []
    for row in rows:
        lookback = row.get("lookback")
        if lookback is None:
            lookback = row["length"] if int(row["window"]) <= 0 else min(int(row["window"]), int(row["length"]))
        out.append(
            {
                "L": int(row["length"]),
                "lookback": int(lookback),
                "window_label": row.get("window_label") or ("full" if int(row["window"]) <= 0 else f"W={row['window']}"),
                "skip_ms": float(row["skip_ms"]),
            }
        )
    out.sort(key=lambda r: (r["L"], -r["lookback"]))
    return out


def print_skip_table(rows: List[Dict]) -> None:
    print("skip only  ·  same L, more lookback = slower", flush=True)
    print(f"{'L':>6}  {'lookback':>8}  {'label':>8}  {'skip_ms':>8}", flush=True)
    for row in skip_table(rows):
        print(
            f"{row['L']:6d}  {row['lookback']:8d}  {row['window_label']:>8}  {row['skip_ms']:8.2f}",
            flush=True,
        )


def median_ms(fn: Callable[[], None], warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--out", default=os.path.join(HERE, "hstu_schedule_bench.json"))
    args = parser.parse_args()

    set_cpu_threads(args.threads)
    name = backend_name()
    print("backend", name, "threads", args.threads, flush=True)
    if not name.startswith("cpp-tiled"):
        raise SystemExit("cpp kernel failed to load: " + name)

    alpha = 1.0 / (args.dim**0.5)
    q0 = torch.randn(1, args.heads, 256, args.dim)
    k0 = torch.randn(1, args.heads, 256, args.dim)
    v0 = torch.randn(1, args.heads, 256, args.dim)
    lens0 = torch.tensor([256], dtype=torch.int64)
    for window in (0, 64):
        a = tiled_hstu_attn_dense(
            q0, k0, v0, lens0, alpha, 256, prefer="auto", max_attn_len=window, schedule="dense"
        )
        b = tiled_hstu_attn_dense(
            q0, k0, v0, lens0, alpha, 256, prefer="auto", max_attn_len=window, schedule="skip"
        )
        err = (a - b).abs().max().item()
        print(f"parity W={window} max_abs_err={err:.3e}", flush=True)
        if err > 3e-3:
            raise SystemExit(f"schedules diverged at window={window}: {err}")
    lengths = [512, 1024, 2048, 4096]
    windows = [0, 256, 512]
    rows: List[Dict] = []
    for length in lengths:
        q = torch.randn(1, args.heads, length, args.dim)
        k = torch.randn(1, args.heads, length, args.dim)
        v = torch.randn(1, args.heads, length, args.dim)
        lens = torch.tensor([length], dtype=torch.int64)
        warmup = 2 if length <= 1024 else 1
        repeats = 7 if length <= 1024 else 3
        for window in windows:
            dense = median_ms(
                lambda w=window: tiled_hstu_attn_dense(
                    q, k, v, lens, alpha, length, prefer="auto", max_attn_len=w, schedule="dense"
                ),
                warmup,
                repeats,
            )
            skip = median_ms(
                lambda w=window: tiled_hstu_attn_dense(
                    q, k, v, lens, alpha, length, prefer="auto", max_attn_len=w, schedule="skip"
                ),
                warmup,
                repeats,
            )
            lookback = length if window <= 0 else min(window, length)
            row = {
                "length": length,
                "window": window,
                "lookback": lookback,
                "window_label": "full" if window <= 0 else f"W={window}",
                "heads": args.heads,
                "dim": args.dim,
                "threads": args.threads,
                "dense_ms": dense,
                "skip_ms": skip,
                "speedup": dense / skip if skip > 0 else None,
            }
            rows.append(row)
    print_skip_table(rows)
    payload = {
        "schema": "hstu-attn-schedule-v2",
        "backend": name,
        "note": (
            "Read skip_ms at the same L while changing lookback. "
            "W=0 means no window (lookback=L). dense is a separate LLM-style baseline "
            "and is not used to judge window cost."
        ),
        "rows": rows,
        "skip_table": skip_table(rows),
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
