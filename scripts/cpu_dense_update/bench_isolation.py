#!/usr/bin/env python3
"""Prove CPU rebuild + generation-flip H2D does not move host-side serve P99.

Phases, stacked so each isolation knob can be ablated:

  serve-only     : append + request H2D, nothing else
  gpu-bg         : same + Green prefill on a compute stream (old path)
  cpu-noiso      : CPU prefill on default cores + unbounded H2D
  cpu-numa       : + GPU-local NUMA pin
  cpu-rdt        : + RDT / SCHED_IDLE (no-ops if unsupported)
  cpu-chunked    : + rate-limited page-sized H2D (full path)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import threading

from commit import AsyncCommitter
from config import IsolationConfig, ModelConfig
from cpu_kernels.prefill import CpuHstuStack
from gpu_serve import GpuInference, harvest_serve
from kv_pages import BlockTable
from topology import apply_rdt, pin_workers_local, set_sched_idle


def pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q / 100.0 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarize(name: str, times: List[float]) -> Dict[str, float]:
    return {
        "name": name,
        "n": len(times),
        "p50_ms": pct(times, 50),
        "p90_ms": pct(times, 90),
        "p99_ms": pct(times, 99),
        "mean_ms": float(sum(times) / max(len(times), 1)),
        "host_e2e": True,
    }


class CpuLoad:
    """Background CPU prefill so LLC/DRAM contention is visible.

    Must not run on the serve thread — that would fold rebuild time into
    host e2e latency and hide the isolation question.
    """

    def __init__(self, model: ModelConfig, length: int = 256) -> None:
        self.stack = CpuHstuStack.random(
            ModelConfig(
                layers=2,
                heads=model.heads,
                head_dim=model.head_dim,
                embedding_dim=model.embedding_dim,
                max_len=length,
            ),
            seed=1,
        )
        self.x = torch.randn(length, model.embedding_dim)
        self.length = length
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.steps = 0

    def start(
        self,
        *,
        pin: bool = False,
        rdt: bool = False,
        device_index: int = 0,
        iso: Optional[IsolationConfig] = None,
    ) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.steps = 0

        def loop() -> None:
            if pin:
                pin_workers_local(device_index, 8, reserve_serve=4)
            if rdt and iso is not None:
                apply_rdt(l3_ways=iso.rdt_l3_ways, mba_pct=iso.rdt_mba_pct)
                set_sched_idle()
            while not self._stop.is_set():
                self.stack.prefill(self.x, [self.length], prefer="auto")
                self.steps += 1

        self._thread = threading.Thread(target=loop, name="cpu-iso-load", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def make_copy_fn(server: GpuInference, committer: AsyncCommitter, length: int):
    width = server.cfg.width
    host = torch.randn(length, width, dtype=committer.dtype)
    if not host.is_pinned():
        try:
            host = host.pin_memory()
        except RuntimeError:
            pass
    seq = [0]

    def fn() -> None:
        committer.poll()
        if committer.pages is not None:
            committer.pages.apply_flips()
        if committer.pending() == 0:
            committer.submit(seq[0] % 1024, 1, length, host_blob=host)
            seq[0] += 1

    return fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--qps", type=float, default=800.0)
    parser.add_argument("--out", default=os.path.join(HERE, "isolation_bench.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("no cuda; skip isolation bench")
        return
    cfg = ModelConfig()
    iso = IsolationConfig(serve_batch=8, ring_slots=8, copy_chunk_users=1)
    print("building GpuInference", flush=True)
    server = GpuInference(cfg, iso, device=args.device)
    pages = BlockTable(cfg, server.device, server.dtype, hbm_pages=2048, host_pages=2048)
    committer = AsyncCommitter(server.device, cfg, iso, pages, pages=pages, max_len=256)
    copy_fn = make_copy_fn(server, committer, length=256)
    load = CpuLoad(cfg, length=256)
    load.stack.prefill(load.x, [load.length], prefer="auto")
    device_index = server.device.index or 0

    phases = [
        ("serve-only", "none", None, False, False, False),
        ("gpu-bg", "gpu", None, False, False, False),
        ("cpu-noiso", "none", copy_fn, True, False, False),
        ("cpu-numa", "none", copy_fn, True, True, False),
        ("cpu-rdt", "none", copy_fn, True, True, True),
        ("cpu-chunked", "cpu_copy", copy_fn, True, True, True),
    ]

    rows = []
    for name, bg, cfn, do_cpu, do_numa, do_rdt in phases:
        print("phase", name, flush=True)
        if do_cpu:
            load.start(
                pin=do_numa,
                rdt=do_rdt,
                device_index=device_index,
                iso=iso,
            )
        times = harvest_serve(
            server,
            seconds=args.seconds,
            epoch="blue",
            bg=bg,
            copy_fn=cfn,
            open_loop_qps=args.qps,
        )
        if do_cpu:
            load.stop()
        row = summarize(name, times)
        row["cpu_steps"] = load.steps
        print(row, flush=True)
        rows.append(row)
        torch.cuda.synchronize(server.device)
        time.sleep(0.2)

    # Keep a 3-row view for the existing figure: serve-only / gpu-bg / cpu-chunked.
    classic = [r for r in rows if r["name"] in ("serve-only", "gpu-bg", "cpu-chunked")]
    if len(classic) == 3:
        classic[2] = dict(classic[2])
        classic[2]["name"] = "cpu-copy"
        plot_rows = [rows[0], rows[1], classic[2]]
    else:
        plot_rows = rows[:3]

    base = next(r for r in plot_rows if r["name"] == "serve-only")
    for row in rows + plot_rows:
        row["p99_delta_ms"] = row["p99_ms"] - base["p99_ms"]
        row["p50_delta_ms"] = row["p50_ms"] - base["p50_ms"]

    payload = {
        "schema": "cpu-dense-update-isolation-v1",
        "device": torch.cuda.get_device_name(server.device),
        "seconds": args.seconds,
        "qps": args.qps,
        "copy_published": committer.published,
        "rows": plot_rows,
        "ablation": rows,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", args.out)
    # CUDAGraph + copy-stream teardown can abort on process exit.
    os._exit(0)


if __name__ == "__main__":
    main()
