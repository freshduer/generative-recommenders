#!/usr/bin/env python3
"""CPU-only HSTU attention: same math, GEMM tile sized for L2.

Window skipping is the GPU kernel's job. Here every run is full causal
(W=0). The knob is the Q/K tile edge: 64 is a GPU-SRAM port; 128/256/512
are host L2 tiles. `strided` is the same 64-tile math without packing
[T,H,D] into a contiguous sgemm.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Dict, List

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cpu_kernels.attention_tiled import (  # noqa: E402
    _try_load_ext,
    backend_name,
    reference_hstu_attn,
    tiled_hstu_attn_dense,
)
from cpu_kernels.prefill import set_cpu_threads  # noqa: E402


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


def check_parity() -> None:
    torch.manual_seed(0)
    heads, length, dim = 2, 96, 32
    q = torch.randn(1, heads, length, dim)
    k = torch.randn(1, heads, length, dim)
    v = torch.randn(1, heads, length, dim)
    lens = torch.tensor([length], dtype=torch.int64)
    alpha = 1.0 / (dim**0.5)
    ref = reference_hstu_attn(q, k, v, lens, alpha, length)
    for name in ("strided", "tile64", "tile256", "l2"):
        got = tiled_hstu_attn_dense(
            q, k, v, lens, alpha, length, prefer="auto", max_attn_len=0, schedule=name
        )
        err = (got - ref).abs().max().item()
        print(f"parity {name} max_abs_err={err:.3e}", flush=True)
        if err > 1e-3:
            raise SystemExit(f"{name} diverged: {err}")


def profile_once(q, k, v, lens, alpha, length, schedule: str, threads: int) -> Dict[str, float]:
    ext = _try_load_ext()
    ext.reset_stats(True)
    tiled_hstu_attn_dense(
        q, k, v, lens, alpha, length, prefer="auto", max_attn_len=0, schedule=schedule
    )
    raw = ext.read_stats()
    ext.reset_stats(False)
    scale = 1e-6 / max(threads, 1)
    return {
        "pack_ms": raw["ns_pack"] * scale,
        "qk_ms": raw["ns_qk"] * scale,
        "silu_ms": raw["ns_silu"] * scale,
        "av_ms": raw["ns_av"] * scale,
        "tiles": raw["keep"] + raw["window_zeroed"],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default=os.path.join(HERE, "hstu_cpu_tile_bench.json"))
    args = parser.parse_args()
    threads = args.threads
    set_cpu_threads(threads)
    name = backend_name()
    print("backend", name, "threads", threads, flush=True)
    if not name.startswith("cpp-tiled"):
        raise SystemExit("cpp kernel failed to load: " + name)
    check_parity()

    heads, dim = 4, 128
    alpha = 1.0 / (dim**0.5)
    schedules = ["strided", "tile64", "tile128", "tile256", "tile512", "l2"]
    lengths = [1024, 2048, 4096]
    rows = []
    for length in lengths:
        torch.manual_seed(length)
        q = torch.randn(1, heads, length, dim)
        k = torch.randn(1, heads, length, dim)
        v = torch.randn(1, heads, length, dim)
        lens = torch.tensor([length], dtype=torch.int64)
        warmup = 1
        repeats = 3 if length >= 2048 else 5
        for schedule in schedules:
            wall = median_ms(
                lambda s=schedule: tiled_hstu_attn_dense(
                    q, k, v, lens, alpha, length, prefer="auto", max_attn_len=0, schedule=s
                ),
                warmup,
                repeats,
            )
            parts = profile_once(q, k, v, lens, alpha, length, schedule, threads)
            row = {"L": length, "schedule": schedule, "wall_ms": wall, **parts}
            rows.append(row)
            print(
                f"L={length} {schedule:8} wall={wall:8.2f}  "
                f"pack={parts['pack_ms']:7.2f} qk={parts['qk_ms']:7.2f} "
                f"silu={parts['silu_ms']:6.2f} av={parts['av_ms']:7.2f} tiles={parts['tiles']}",
                flush=True,
            )

    base = {r["L"]: r["wall_ms"] for r in rows if r["schedule"] == "tile64"}
    for row in rows:
        row["vs_tile64"] = base[row["L"]] / row["wall_ms"] if row["wall_ms"] else None

    out = args.out
    payload = {
        "schema": "hstu-cpu-tile-v1",
        "backend": name,
        "threads": threads,
        "heads": heads,
        "dim": dim,
        "window": 0,
        "note": (
            "W=0, same HSTU math as the GPU full-causal kernel. "
            "tile64 repeats a GPU-sized step and repacks K every time. "
            "tile128/256 keep a larger GEMM in the 2 MiB L2. "
            "tile512 spills. l2 packs each head once, then uses tile 256. "
            "pack/qk/silu/av are thread-averaged; wall includes the imbalance tail."
        ),
        "rows": rows,
    }
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
