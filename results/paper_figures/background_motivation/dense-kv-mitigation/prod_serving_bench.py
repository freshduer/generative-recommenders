#!/usr/bin/env python3
"""Production-style dual-dense serving on one GPU.

The motivation figure mixes empty-GPU kernel times with a traffic trace.
This bench keeps batch-8 HSTU serving running, holds two dense copies and two
KV namespaces in HBM, and measures serving P50/P99 while a second stream
prefills the green epoch — the actual cutover interference a reviewer cares about.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import bench_cropped_kv_latency as bench

LENGTH = 8192
SERVE_BATCH = 8
WARM_BATCH = 8
HOT_USERS = 64


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = q / 100.0 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def snapshot_mem(device: torch.device) -> Dict[str, float]:
    torch.cuda.synchronize(device)
    return {
        "allocated_mb": torch.cuda.memory_allocated(device) / (1024 ** 2),
        "reserved_mb": torch.cuda.memory_reserved(device) / (1024 ** 2),
        "max_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
    }


def param_mb(module: torch.nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in module.parameters()) / (1024 ** 2)


def kv_mb(keys: List[torch.Tensor], values: List[torch.Tensor]) -> float:
    tensors = list(keys) + list(values)
    return sum(t.numel() * t.element_size() for t in tensors) / (1024 ** 2)


def make_kv(layers, batch: int, length: int, dim: int, device: torch.device, fill: bool = True):
    factory = torch.randn if fill else torch.empty
    keys = [
        factory(batch, length, int(layer._num_heads), dim, device=device)
        for layer in layers
    ]
    values = [
        factory(batch, length, int(layer._num_heads), dim, device=device)
        for layer in layers
    ]
    return keys, values


def capture_append_graph(
    layers,
    hidden: torch.Tensor,
    keys: List[torch.Tensor],
    values: List[torch.Tensor],
    stream: torch.cuda.Stream,
    device: torch.device,
):
    def fn():
        bench.hstu_append(layers, hidden, keys, values)

    for _ in range(8):
        fn()
    torch.cuda.synchronize(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn()
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    return graph


class DualDenseServer:
    """One GPU, two HSTU copies, two KV working sets, two CUDA streams."""

    def __init__(
        self,
        *,
        device: torch.device,
        length: int,
        serve_batch: int,
        warm_batch: int,
        hot_users: int,
        dim: int,
        blocks: int,
    ) -> None:
        self.device = device
        self.length = length
        self.serve_batch = serve_batch
        self.warm_batch = warm_batch
        self.dim = dim
        blue = bench.build_hstu(
            num_items=4096, max_seq=max(length, 10240), dim=dim, n_blocks=blocks, dropout=0.0
        ).to(device)
        blue.eval()
        green = copy.deepcopy(blue)
        with torch.no_grad():
            for param in green.parameters():
                param.add_(0.01 * torch.randn_like(param))
        self.blue = blue
        self.green = green
        self.blue_layers = bench.attention_layers(blue)
        self.green_layers = bench.attention_layers(green)
        heads = int(self.blue_layers[0]._num_heads)
        self.heads = heads

        self.blue_hidden = torch.randn(serve_batch, dim, device=device)
        self.green_hidden = torch.randn(serve_batch, dim, device=device)
        self.blue_keys, self.blue_values = make_kv(
            self.blue_layers, serve_batch, length, dim, device
        )
        self.green_keys, self.green_values = make_kv(
            self.green_layers, serve_batch, length, dim, device
        )
        self.warm_hidden = torch.randn(warm_batch, length, dim, device=device)
        self.warm_mask = torch.tril(torch.ones(length, length, device=device)).view(
            1, 1, length, length
        )

        # Resident dual-namespace KV for hot users (memory tax, not in the kernel).
        self.pool_users = 0
        self.pool_mb = 0.0
        if hot_users > 0:
            try:
                self.blue_pool_k, self.blue_pool_v = make_kv(
                    self.blue_layers, hot_users, length, dim, device, fill=False
                )
                self.green_pool_k, self.green_pool_v = make_kv(
                    self.green_layers, hot_users, length, dim, device, fill=False
                )
                self.pool_users = hot_users
                self.pool_mb = kv_mb(self.blue_pool_k, self.blue_pool_v) + kv_mb(
                    self.green_pool_k, self.green_pool_v
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.pool_users = 0
                self.pool_mb = 0.0

        # High priority = lower CUDA priority number.
        self.serve_stream = torch.cuda.Stream(device=device, priority=-1)
        self.warm_stream = torch.cuda.Stream(device=device, priority=0)
        self.blue_append = capture_append_graph(
            self.blue_layers,
            self.blue_hidden,
            self.blue_keys,
            self.blue_values,
            self.serve_stream,
            device,
        )
        self.green_append = capture_append_graph(
            self.green_layers,
            self.green_hidden,
            self.green_keys,
            self.green_values,
            self.serve_stream,
            device,
        )
        self.warm_busy = False
        self.warm_end = torch.cuda.Event()
        self.users_warmed = 0

    def memory_report(self) -> Dict[str, float]:
        report = snapshot_mem(self.device)
        report.update(
            {
                "blue_dense_mb": param_mb(self.blue),
                "green_dense_mb": param_mb(self.green),
                "blue_working_kv_mb": kv_mb(self.blue_keys, self.blue_values),
                "green_working_kv_mb": kv_mb(self.green_keys, self.green_values),
                "dual_hot_pool_mb": self.pool_mb,
                "hot_users_per_namespace": self.pool_users,
            }
        )
        return report

    def serve_append(self, epoch: str) -> None:
        graph = self.blue_append if epoch == "blue" else self.green_append
        with torch.cuda.stream(self.serve_stream):
            graph.replay()

    def serve_full_green(self) -> None:
        with torch.cuda.stream(self.serve_stream):
            bench.hstu_full(self.green_layers, self.warm_hidden, self.warm_mask)

    def poll_warmup(self) -> None:
        if self.warm_busy and self.warm_end.query():
            self.warm_busy = False
            self.users_warmed += self.warm_batch

    def issue_warmup(self) -> None:
        self.poll_warmup()
        if self.warm_busy:
            return
        with torch.cuda.stream(self.warm_stream):
            bench.hstu_full(self.green_layers, self.warm_hidden, self.warm_mask)
            self.warm_end.record(self.warm_stream)
        self.warm_busy = True

    def drain_warmup(self) -> None:
        self.warm_stream.synchronize()
        self.poll_warmup()


def harvest_loop(
    server: DualDenseServer,
    *,
    seconds: float,
    serve_fn: Callable[[], None],
    warmup: bool,
    epoch: str,
    ring: int = 32,
) -> Tuple[List[float], List[float], int]:
    """Run serving for `seconds`. Returns (batch_ms, wall_s, users_warmed_delta)."""
    device = server.device
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ring)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(ring)]
    batch_ms: List[float] = []
    wall_s: List[float] = []
    t0 = time.perf_counter()
    warmed0 = server.users_warmed
    step = 0
    while time.perf_counter() - t0 < seconds:
        slot = step % ring
        if step >= ring:
            ends[slot].synchronize()
            batch_ms.append(float(starts[slot].elapsed_time(ends[slot])))
            wall_s.append(time.perf_counter() - t0)
        if warmup:
            server.issue_warmup()
        with torch.cuda.stream(server.serve_stream):
            starts[slot].record(server.serve_stream)
        serve_fn()
        with torch.cuda.stream(server.serve_stream):
            ends[slot].record(server.serve_stream)
        step += 1
    remaining_start = 0 if step < ring else step - ring
    for index in range(remaining_start, step):
        slot = index % ring
        ends[slot].synchronize()
        batch_ms.append(float(starts[slot].elapsed_time(ends[slot])))
        wall_s.append(time.perf_counter() - t0)
    if warmup:
        server.drain_warmup()
    torch.cuda.synchronize(device)
    return batch_ms, wall_s, int(server.users_warmed - warmed0)


def summarize_latencies(
    batch_ms: List[float], serve_batch: int
) -> Dict[str, float]:
    per_req = [ms / serve_batch for ms in batch_ms]
    return {
        "n_batches": len(batch_ms),
        "p50_batch_ms": percentile(batch_ms, 50),
        "p95_batch_ms": percentile(batch_ms, 95),
        "p99_batch_ms": percentile(batch_ms, 99),
        "p50_request_ms": percentile(per_req, 50),
        "p95_request_ms": percentile(per_req, 95),
        "p99_request_ms": percentile(per_req, 99),
        "mean_request_ms": float(np.mean(per_req)) if per_req else 0.0,
        "throughput_qps": float(serve_batch * len(batch_ms) / max(sum(batch_ms) / 1000.0, 1e-9)),
    }


def exclusive_warmup_users_per_sec(server: DualDenseServer, seconds: float) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize(server.device)
    t0 = time.perf_counter()
    users = 0
    while time.perf_counter() - t0 < seconds:
        bench.hstu_full(server.green_layers, server.warm_hidden, server.warm_mask)
        users += server.warm_batch
    torch.cuda.synchronize(server.device)
    elapsed = time.perf_counter() - t0
    return users / max(elapsed, 1e-9)


def run_scenarios(server: DualDenseServer, args: argparse.Namespace) -> Dict:
    serve_batch = server.serve_batch
    traces = {}

    def take(name: str, seconds: float, serve_fn, warmup: bool, epoch: str) -> Dict:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(server.device)
        batch_ms, wall_s, warmed = harvest_loop(
            server, seconds=seconds, serve_fn=serve_fn, warmup=warmup, epoch=epoch
        )
        stats = summarize_latencies(batch_ms, serve_batch)
        stats["wall_s"] = float(wall_s[-1]) if wall_s else seconds
        stats["users_warmed"] = warmed
        stats["warmup_users_per_sec"] = warmed / max(stats["wall_s"], 1e-9)
        traces[name] = {
            "batch_ms": [round(x, 4) for x in batch_ms],
            "wall_s": [round(x, 5) for x in wall_s],
        }
        print(
            f"{name:22s}  p50={stats['p50_request_ms']:.3f} ms  "
            f"p99={stats['p99_request_ms']:.3f} ms  "
            f"qps={stats['throughput_qps']:.0f}  "
            f"warmed={warmed}  warm/s={stats['warmup_users_per_sec']:.2f}",
            flush=True,
        )
        return stats

    print("exclusive green warmup...", flush=True)
    exclusive = exclusive_warmup_users_per_sec(server, args.exclusive_s)
    print(f"exclusive_warmup          {exclusive:.2f} users/s", flush=True)

    phases = {}
    phases["baseline_append"] = take(
        "baseline_append",
        args.baseline_s,
        lambda: server.serve_append("blue"),
        warmup=False,
        epoch="blue",
    )
    phases["swr_append_plus_warmup"] = take(
        "swr_append_plus_warmup",
        args.warmup_s,
        lambda: server.serve_append("blue"),
        warmup=True,
        epoch="blue",
    )
    phases["green_append_after_warm"] = take(
        "green_append_after_warm",
        args.after_s,
        lambda: server.serve_append("green"),
        warmup=False,
        epoch="green",
    )
    phases["naive_full_prefill"] = take(
        "naive_full_prefill",
        args.naive_s,
        server.serve_full_green,
        warmup=False,
        epoch="green",
    )
    return {
        "exclusive_warmup_users_per_sec": exclusive,
        "phases": phases,
        "traces": traces,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=LENGTH)
    parser.add_argument("--serve-batch", type=int, default=SERVE_BATCH)
    parser.add_argument("--warm-batch", type=int, default=WARM_BATCH)
    parser.add_argument("--hot-users", type=int, default=HOT_USERS)
    parser.add_argument("--baseline-s", type=float, default=3.0)
    parser.add_argument("--naive-s", type=float, default=3.0)
    parser.add_argument("--warmup-s", type=float, default=6.0)
    parser.add_argument("--after-s", type=float, default=2.0)
    parser.add_argument("--exclusive-s", type=float, default=2.0)
    return parser.parse_args()


def main() -> str:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("production serving bench requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    print("building dual dense...", flush=True)
    server = DualDenseServer(
        device=device,
        length=args.length,
        serve_batch=args.serve_batch,
        warm_batch=args.warm_batch,
        hot_users=args.hot_users,
        dim=bench.DIM,
        blocks=bench.BLOCKS,
    )
    memory = server.memory_report()
    print(json.dumps(memory, indent=2), flush=True)
    measured = run_scenarios(server, args)
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "serving": (
                "closed-loop CUDA-graph HSTU KV-append, batch=8, L=8192, "
                "high-priority stream; GPU never idles waiting for CPU traffic"
            ),
            "dual_dense": (
                "two independent HSTU copies resident in HBM; green weights are "
                "a perturbed clone of blue (new dense epoch)"
            ),
            "dual_kv": (
                "two serving working-sets plus a dual hot-user KV pool; "
                "prefill writes the green namespace"
            ),
            "naive": "serving stream runs full LxL prefill (all KV invalid)",
            "swr_warmup": (
                "serving stays on blue append; low-priority stream prefills green "
                "in parallel; then serving switches to green append"
            ),
        },
        "config": {
            "sequence_length": args.length,
            "serve_batch": args.serve_batch,
            "warm_batch": args.warm_batch,
            "dim": bench.DIM,
            "blocks": bench.BLOCKS,
            "heads": server.heads,
            "hot_users_per_namespace": server.pool_users,
        },
        "memory": memory,
        **measured,
    }
    out = os.path.join(HERE, "prod_serving.json")
    with open(out, "w") as handle:
        json.dump(payload, handle)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
