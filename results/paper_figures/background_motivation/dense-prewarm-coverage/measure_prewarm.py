#!/usr/bin/env python3
"""Measure exclusive vs concurrent green-KV prewarm on one GPU.

Serving (blue KV-append) stays on a high-priority CUDA stream. Green-namespace
full prefills run on a low-priority stream. Writes prewarm_bench.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import time

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MITIGATION = os.path.join(HERE, "..", "dense-kv-mitigation")
SCRIPTS = os.path.join(REPO, "scripts")
for path in (MITIGATION, SCRIPTS):
    if path not in sys.path:
        sys.path.insert(0, path)

import prod_serving_bench as prod


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--length", type=int, default=prod.LENGTH)
    parser.add_argument("--serve-batch", type=int, default=prod.SERVE_BATCH)
    parser.add_argument("--warm-batch", type=int, default=prod.WARM_BATCH)
    parser.add_argument("--hot-users", type=int, default=prod.HOT_USERS)
    parser.add_argument("--exclusive-s", type=float, default=3.0)
    parser.add_argument("--baseline-s", type=float, default=4.0)
    parser.add_argument("--concurrent-s", type=float, default=8.0)
    return parser.parse_args()


def oom_attempts(
    hot_users: int, length: int, serve_batch: int, warm_batch: int
) -> List[Tuple[int, int, int, int]]:
    rows = [
        (hot_users, length, serve_batch, warm_batch),
        (0, length, serve_batch, warm_batch),
        (0, min(length, 4096), serve_batch, warm_batch),
        (0, min(length, 2048), serve_batch, warm_batch),
    ]
    seen = set()
    unique = []
    for row in rows:
        if row in seen:
            continue
        seen.add(row)
        unique.append(row)
    return unique


def build_server(
    device: torch.device,
    *,
    length: int,
    serve_batch: int,
    warm_batch: int,
    hot_users: int,
) -> Tuple[prod.DualDenseServer, Dict[str, int], List[str]]:
    notes: List[str] = []
    last_err: Optional[BaseException] = None
    for hu, seq_len, sb, wb in oom_attempts(
        hot_users, length, serve_batch, warm_batch
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print(
            f"building DualDenseServer hot={hu} L={seq_len} "
            f"serve_batch={sb} warm_batch={wb}",
            flush=True,
        )
        try:
            server = prod.DualDenseServer(
                device=device,
                length=seq_len,
                serve_batch=sb,
                warm_batch=wb,
                hot_users=hu,
                dim=prod.bench.DIM,
                blocks=prod.bench.BLOCKS,
            )
            cfg = {
                "hot_users": int(server.pool_users),
                "length": int(seq_len),
                "serve_batch": int(sb),
                "warm_batch": int(wb),
            }
            if hu != hot_users or seq_len != length:
                notes.append(
                    f"OOM fallback: requested hot={hot_users} L={length}, "
                    f"using hot={server.pool_users} L={seq_len}"
                )
            elif hu > 0 and server.pool_users == 0:
                notes.append("hot-user KV pool OOM; pool disabled inside DualDenseServer")
            return server, cfg, notes
        except torch.cuda.OutOfMemoryError as err:
            last_err = err
            notes.append(f"OOM at hot={hu} L={seq_len} serve={sb} warm={wb}")
            print(notes[-1], flush=True)
            torch.cuda.empty_cache()
    raise RuntimeError(f"could not build DualDenseServer: {last_err}")


def exclusive_warmup_users_per_sec(server: prod.DualDenseServer, seconds: float) -> float:
    torch.cuda.empty_cache()
    torch.cuda.synchronize(server.device)
    t0 = time.perf_counter()
    users = 0
    with torch.cuda.stream(server.warm_stream):
        while time.perf_counter() - t0 < seconds:
            prod.bench.hstu_full(server.green_layers, server.warm_hidden, server.warm_mask)
            users += server.warm_batch
    server.warm_stream.synchronize()
    torch.cuda.synchronize(server.device)
    elapsed = time.perf_counter() - t0
    return users / max(elapsed, 1e-9)


def take_phase(
    server: prod.DualDenseServer,
    name: str,
    seconds: float,
    *,
    warmup: bool,
) -> Dict[str, float]:
    torch.cuda.empty_cache()
    torch.cuda.synchronize(server.device)
    batch_ms, wall_s, warmed = prod.harvest_loop(
        server,
        seconds=seconds,
        serve_fn=lambda: server.serve_append("blue"),
        warmup=warmup,
        epoch="blue",
    )
    stats = prod.summarize_latencies(batch_ms, server.serve_batch)
    stats["wall_s"] = float(wall_s[-1]) if wall_s else seconds
    stats["users_warmed"] = int(warmed)
    stats["warmup_users_per_sec"] = warmed / max(stats["wall_s"], 1e-9)
    print(
        f"{name:22s}  p50={stats['p50_request_ms']:.3f} ms  "
        f"p99={stats['p99_request_ms']:.3f} ms  "
        f"mean={stats['mean_request_ms']:.3f} ms  "
        f"warmed={warmed}  warm/s={stats['warmup_users_per_sec']:.2f}",
        flush=True,
    )
    return stats


def main() -> str:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("measure_prewarm requires CUDA")
    device = torch.device(args.device)
    if device.index not in (None, 0) and str(device) != "cuda:0":
        raise SystemExit("this experiment uses cuda:0 only")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    server, cfg, notes = build_server(
        device,
        length=args.length,
        serve_batch=args.serve_batch,
        warm_batch=args.warm_batch,
        hot_users=args.hot_users,
    )
    memory = server.memory_report()
    print(json.dumps(memory, indent=2), flush=True)

    print("exclusive green warmup (low-priority stream, no serving)...", flush=True)
    exclusive = exclusive_warmup_users_per_sec(server, args.exclusive_s)
    print(f"exclusive_warmup          {exclusive:.2f} users/s", flush=True)

    phases: Dict[str, Dict[str, float]] = {}
    phases["baseline_append"] = take_phase(
        server, "baseline_append", args.baseline_s, warmup=False
    )

    concurrent_fallback = None
    try:
        phases["swr_append_plus_warmup"] = take_phase(
            server, "swr_append_plus_warmup", args.concurrent_s, warmup=True
        )
        concurrent = float(phases["swr_append_plus_warmup"]["warmup_users_per_sec"])
        if concurrent <= 0:
            raise RuntimeError("concurrent warmup reported 0 users/s")
    except Exception as err:
        concurrent_fallback = f"{type(err).__name__}: {err}"
        notes.append(
            "concurrent warmup failed; exclusive rate used for wall-clock "
            f"({concurrent_fallback})"
        )
        print(notes[-1], flush=True)
        traceback.print_exc()
        concurrent = float(exclusive)
        phases["swr_append_plus_warmup"] = {
            "error": concurrent_fallback,
            "warmup_users_per_sec": concurrent,
            "p50_request_ms": None,
            "p99_request_ms": None,
            "mean_request_ms": None,
        }

    idle = phases["baseline_append"]
    busy = phases["swr_append_plus_warmup"]
    idle_mean = float(idle.get("mean_request_ms") or 0.0)
    busy_mean = float(busy.get("mean_request_ms") or 0.0)
    append_scale = (
        busy_mean / idle_mean if idle_mean > 0.0 and busy_mean > 0.0 else None
    )

    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "serve_stream": "priority=-1, blue-epoch KV-append CUDA graph",
            "warm_stream": "priority=0, green-namespace full LxL prefill",
            "exclusive": "low-priority stream only; no serving",
            "concurrent": (
                "closed-loop high-priority append plus low-priority green prefill"
            ),
        },
        "config": {
            "sequence_length": cfg["length"],
            "serve_batch": cfg["serve_batch"],
            "warm_batch": cfg["warm_batch"],
            "dim": prod.bench.DIM,
            "blocks": prod.bench.BLOCKS,
            "heads": server.heads,
            "hot_users_per_namespace": cfg["hot_users"],
            "requested_hot_users": args.hot_users,
            "requested_length": args.length,
        },
        "memory": memory,
        "exclusive_warmup_users_per_sec": float(exclusive),
        "concurrent_warmup_users_per_sec": float(concurrent),
        "concurrent_fallback": concurrent_fallback,
        "append_scale_busy_over_idle": append_scale,
        "phases": phases,
        "notes": notes,
        "rate_source": (
            "exclusive"
            if concurrent_fallback
            else "concurrent_lowpri_green_with_highpri_append"
        ),
    }
    out = os.path.join(HERE, "prewarm_bench.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(
        f"exclusive={exclusive:.2f} users/s  concurrent={concurrent:.2f} users/s  "
        f"append_scale={append_scale}  {out}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    main()
