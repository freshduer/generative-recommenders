#!/usr/bin/env python3
"""Measure the real cost of one vs two dense KV namespaces on a live GPU.

Previously the hot-user pool was allocated and never read, so dual-dense
looked free. This bench (1) finds how many users actually fit, (2) serves
batch-8 by gathering those users' KV, (3) repeats with two namespaces.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import bench_cropped_kv_latency as bench


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q / 100.0 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def mb(nbytes: int) -> float:
    return nbytes / (1024 ** 2)


def bytes_per_user(n_layers: int, length: int, heads: int, dim: int, dtype: torch.dtype) -> int:
    el = torch.tensor([], dtype=dtype).element_size()
    # K and V per layer.
    return n_layers * 2 * length * heads * dim * el


def alloc_pool(n_layers: int, users: int, length: int, heads: int, dim: int, device, dtype):
    keys = [
        torch.empty(users, length, heads, dim, device=device, dtype=dtype)
        for _ in range(n_layers)
    ]
    values = [
        torch.empty(users, length, heads, dim, device=device, dtype=dtype)
        for _ in range(n_layers)
    ]
    return keys, values


def max_fit_users(
    n_layers: int,
    length: int,
    heads: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    namespaces: int,
    reserve_mb: float,
) -> Tuple[int, float]:
    """Binary search how many unique users fit with `namespaces` KV copies."""
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info(device)
    usable = max(int(free_b - reserve_mb * 1024 ** 2), 0)
    per = bytes_per_user(n_layers, length, heads, dim, dtype) * namespaces
    hi = max(usable // max(per, 1), 1)
    lo = 0
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == 0:
            lo = 1
            continue
        try:
            keys, values = alloc_pool(n_layers, mid, length, heads, dim, device, dtype)
            torch.cuda.synchronize(device)
            best = mid
            del keys, values
            torch.cuda.empty_cache()
            lo = mid + 1
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            hi = mid - 1
    return best, mb(best * per)


@torch.inference_mode()
def gather_append(
    layers,
    hidden: torch.Tensor,
    pool_k: List[torch.Tensor],
    pool_v: List[torch.Tensor],
    work_k: List[torch.Tensor],
    work_v: List[torch.Tensor],
    index: torch.Tensor,
) -> None:
    for src_k, src_v, dst_k, dst_v in zip(pool_k, pool_v, work_k, work_v):
        dst_k.copy_(src_k.index_select(0, index))
        dst_v.copy_(src_v.index_select(0, index))
    bench.hstu_append(layers, hidden, work_k, work_v)


def measure_gather_append(
    layers,
    hidden,
    pool_k,
    pool_v,
    work_k,
    work_v,
    n_users: int,
    batch: int,
    device: torch.device,
    seconds: float,
) -> Dict[str, float]:
    index = torch.randint(0, n_users, (batch,), device=device)
    # warmup
    for _ in range(8):
        torch.randint(0, n_users, (batch,), device=device, out=index)
        gather_append(layers, hidden, pool_k, pool_v, work_k, work_v, index)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: List[float] = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        torch.randint(0, n_users, (batch,), device=device, out=index)
        start.record()
        gather_append(layers, hidden, pool_k, pool_v, work_k, work_v, index)
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    per = [ms / batch for ms in samples]
    return {
        "n_batches": len(samples),
        "p50_request_ms": percentile(per, 50),
        "p99_request_ms": percentile(per, 99),
        "mean_request_ms": sum(per) / max(len(per), 1),
        "qps": batch * len(samples) / max(sum(samples) / 1000.0, 1e-9),
        "wall_s": time.perf_counter() - t0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--serve-batch", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--reserve-mb", type=float, default=3072.0)
    return parser.parse_args()


def main() -> str:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    free0, total = torch.cuda.mem_get_info(device)
    print(
        f"GPU {torch.cuda.get_device_name(device)}  "
        f"free={mb(free0):.0f} / total={mb(total):.0f} MB",
        flush=True,
    )

    print("loading one HSTU...", flush=True)
    model = bench.build_hstu(
        num_items=4096,
        max_seq=max(args.length, 10240),
        dim=bench.DIM,
        n_blocks=bench.BLOCKS,
        dropout=0.0,
    ).to(device)
    model.eval()
    layers = bench.attention_layers(model)
    heads = int(layers[0]._num_heads)
    dim = bench.DIM
    n_layers = len(layers)
    dtype = torch.float32
    per_user_mb = mb(bytes_per_user(n_layers, args.length, heads, dim, dtype))
    print(
        f"KV {per_user_mb:.2f} MB/user/namespace  "
        f"(L={args.length} layers={n_layers} fp32)",
        flush=True,
    )

    print("probing capacity...", flush=True)
    max_1, mb_1 = max_fit_users(
        n_layers, args.length, heads, dim, device, dtype, namespaces=1, reserve_mb=args.reserve_mb
    )
    max_2, mb_2 = max_fit_users(
        n_layers, args.length, heads, dim, device, dtype, namespaces=2, reserve_mb=args.reserve_mb
    )
    print(f"1 dense max unique users: {max_1}  ({mb_1:.0f} MB)", flush=True)
    print(f"2 dense max unique users: {max_2}  ({mb_2:.0f} MB)", flush=True)

    hidden = torch.randn(args.serve_batch, dim, device=device)
    work_k = [
        torch.empty(args.serve_batch, args.length, heads, dim, device=device)
        for _ in range(n_layers)
    ]
    work_v = [
        torch.empty(args.serve_batch, args.length, heads, dim, device=device)
        for _ in range(n_layers)
    ]

    configs = [
        ("one_dense_max", 1, max_1),
        ("two_dense_max", 2, max_2),
        ("two_dense_same_as_one", 2, max_1),  # may OOM; that's the point
    ]
    results = {}
    for name, namespaces, users in configs:
        if users <= args.serve_batch:
            results[name] = {"error": "too few users"}
            continue
        torch.cuda.empty_cache()
        try:
            pools = []
            for _ in range(namespaces):
                pools.append(
                    alloc_pool(n_layers, users, args.length, heads, dim, device, dtype)
                )
            # Serve from namespace 0 (live epoch). Extra namespace just occupies HBM.
            pool_k, pool_v = pools[0]
            print(
                f"serve {name}: namespaces={namespaces} users={users} ...",
                flush=True,
            )
            stats = measure_gather_append(
                layers,
                hidden,
                pool_k,
                pool_v,
                work_k,
                work_v,
                users,
                args.serve_batch,
                device,
                args.seconds,
            )
            stats["users"] = users
            stats["namespaces"] = namespaces
            stats["pool_mb"] = users * per_user_mb * namespaces
            results[name] = stats
            print(
                f"  p50={stats['p50_request_ms']:.3f} ms  "
                f"p99={stats['p99_request_ms']:.3f} ms  "
                f"qps={stats['qps']:.0f}  pool={stats['pool_mb']:.0f} MB",
                flush=True,
            )
            del pools
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results[name] = {
                "error": "OOM",
                "users": users,
                "namespaces": namespaces,
                "pool_mb": users * per_user_mb * namespaces,
            }
            print(f"  OOM at users={users} namespaces={namespaces}", flush=True)

    # Dual-dense extra weights: clone and measure append again at two_dense_max if it fitted.
    two = results.get("two_dense_max")
    if two and "error" not in two:
        print("loading second dense for latency check...", flush=True)
        green = copy.deepcopy(model)
        with torch.no_grad():
            for param in green.parameters():
                param.add_(0.01 * torch.randn_like(param))
        green_layers = bench.attention_layers(green)
        users = int(two["users"])
        pool_k, pool_v = alloc_pool(n_layers, users, args.length, heads, dim, device, dtype)
        stats = measure_gather_append(
            green_layers,
            hidden,
            pool_k,
            pool_v,
            work_k,
            work_v,
            users,
            args.serve_batch,
            device,
            args.seconds,
        )
        stats["users"] = users
        stats["namespaces"] = 2
        stats["second_dense_mb"] = sum(
            p.numel() * p.element_size() for p in green.parameters()
        ) / (1024 ** 2)
        results["two_dense_plus_second_weights"] = stats
        print(
            f"  second dense p50={stats['p50_request_ms']:.3f} ms  "
            f"p99={stats['p99_request_ms']:.3f} ms  "
            f"extra_weights={stats['second_dense_mb']:.2f} MB",
            flush=True,
        )

    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "free_mb_at_start": mb(free0),
        "total_mb": mb(total),
        "mb_per_user_per_namespace": per_user_mb,
        "max_users_one_dense": max_1,
        "max_users_two_dense": max_2,
        "capacity_ratio": (max_2 / max_1) if max_1 else 0.0,
        "reserve_mb": args.reserve_mb,
        "config": {
            "sequence_length": args.length,
            "serve_batch": args.serve_batch,
            "dim": dim,
            "blocks": n_layers,
            "heads": heads,
        },
        "results": results,
        "note": (
            "Capacity is unique users whose full L=8192 KV fits in the free HBM "
            "after leaving reserve_mb for activations. Serving always gathers "
            "batch=8 from that pool then does KV-append."
        ),
    }
    out = os.path.join(HERE, "prod_cost.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
