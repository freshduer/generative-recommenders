#!/usr/bin/env python3
"""Microbench: materializing SiLU-attn vs tiled Python vs tiled C++."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from config import ModelConfig
from cpu_kernels.attention_tiled import (
    backend_name,
    reference_hstu_attn,
    tiled_hstu_attn_dense,
)
from cpu_kernels.prefill import CpuHstuStack, set_cpu_threads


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


def bench_attn(lengths: List[int], heads: int, dim: int, threads: int) -> List[Dict]:
    set_cpu_threads(threads)
    rows = []
    alpha = 1.0 / (dim**0.5)
    for length in lengths:
        batch = 1
        q = torch.randn(batch, heads, length, dim)
        k = torch.randn(batch, heads, length, dim)
        v = torch.randn(batch, heads, length, dim)
        lens = torch.tensor([length], dtype=torch.int64)
        warmup = 3 if length <= 1024 else 1
        repeats = 9 if length <= 1024 else 3
        row: Dict = {"length": length, "heads": heads, "dim": dim, "threads": threads}
        if length <= 2048:
            row["pytorch_materialize_ms"] = median_ms(
                lambda: reference_hstu_attn(q, k, v, lens, alpha, length),
                warmup,
                repeats,
            )
        else:
            row["pytorch_materialize_ms"] = None
        row["python_tiled_ms"] = median_ms(
            lambda: tiled_hstu_attn_dense(q, k, v, lens, alpha, length, prefer="python"),
            warmup,
            repeats,
        )
        if backend_name().startswith("cpp-tiled"):
            row["cpp_tiled_ms"] = median_ms(
                lambda: tiled_hstu_attn_dense(q, k, v, lens, alpha, length, prefer="auto"),
                warmup,
                repeats,
            )
        else:
            row["cpp_tiled_ms"] = None
        best = row["cpp_tiled_ms"] or row["python_tiled_ms"]
        ref = row["pytorch_materialize_ms"] or row["python_tiled_ms"]
        row["speedup_vs_materialize"] = None if not row["pytorch_materialize_ms"] else ref / best
        print(
            f"L={length:5d}  mat={row['pytorch_materialize_ms']}  "
            f"py={row['python_tiled_ms']:.2f}  cpp={row['cpp_tiled_ms']}  threads={threads}",
            flush=True,
        )
        rows.append(row)
    return rows


def _fit_quadratic(lengths: List[int], times: List[float], layers: int, threads: int) -> Dict:
    import numpy as np

    x = np.asarray(lengths, dtype=np.float64)
    y = np.asarray(times, dtype=np.float64)
    a_mat = np.stack([np.ones_like(x), x, x * x], axis=1)
    coef, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    payload = {
        "threads": threads,
        "layers": layers,
        "a": float(max(coef[0], 0.0)),
        "b": float(max(coef[1], 0.0)),
        "c": float(max(coef[2], 0.0)),
        "points": [{"length": int(l), "ms": float(t)} for l, t in zip(lengths, times)],
    }
    return payload


def bench_prefill(lengths: List[int], threads: int) -> List[Dict]:
    set_cpu_threads(threads)
    cfg = ModelConfig(layers=2, heads=4, head_dim=64, embedding_dim=256, max_len=max(lengths))
    stack = CpuHstuStack.random(cfg, seed=1)
    stack_bf16 = CpuHstuStack.random(cfg, seed=1, compute_dtype=torch.bfloat16)
    rows = []
    for length in lengths:
        x = torch.randn(length, cfg.embedding_dim)
        prefer = "auto" if backend_name().startswith("cpp") else "python"
        ms = median_ms(lambda: stack.prefill(x, [length], prefer=prefer), warmup=1, repeats=3)
        ms_last = median_ms(
            lambda: stack.prefill(x, [length], prefer=prefer, last_layer_kv_only=True),
            warmup=1,
            repeats=3,
        )
        ms_bf16 = median_ms(
            lambda: stack_bf16.prefill(x, [length], prefer=prefer, last_layer_kv_only=True),
            warmup=1,
            repeats=3,
        )
        rows.append(
            {
                "length": length,
                "layers": cfg.layers,
                "ms": ms,
                "ms_last_kv_only": ms_last,
                "ms_bf16_last": ms_bf16,
                "tokens_per_s": 1000.0 * length / max(ms, 1e-6),
                "backend": prefer,
            }
        )
        print(
            f"prefill L={length:5d}  {ms:.2f} ms  last={ms_last:.2f}  bf16={ms_bf16:.2f}  "
            f"{rows[-1]['tokens_per_s']:.0f} tok/s",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--out", default=os.path.join(HERE, "kernel_bench.json"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    lengths = [256, 512, 1024] if args.quick else [256, 512, 1024, 2048, 4096]
    prefill_lengths = [256, 512, 1024] if args.quick else [256, 512, 1024, 2048]
    prefill = bench_prefill(prefill_lengths, args.threads)
    fit = _fit_quadratic(
        [r["length"] for r in prefill],
        [r["ms"] for r in prefill],
        layers=2,
        threads=args.threads,
    )
    cost_path = os.path.join(HERE, "measured_cost.json")
    with open(cost_path, "w") as handle:
        json.dump(fit, handle, indent=2)
    payload = {
        "schema": "cpu-dense-update-kernel-v1",
        "backend": backend_name(),
        "threads": args.threads,
        "attention": bench_attn(lengths, heads=4, dim=128, threads=args.threads),
        "prefill": prefill,
        "measured_cost": fit,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", args.out)
    print("wrote", cost_path)


if __name__ == "__main__":
    main()
