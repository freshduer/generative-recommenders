#!/usr/bin/env python3
"""AIMD reaction: step serve QPS up and watch rebuild threads back off.

Uses the same host-side e2e P99 the controller observes in production.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seconds", type=float, default=24.0)
    p.add_argument("--low-qps", type=float, default=80.0)
    p.add_argument("--high-qps", type=float, default=220.0)
    p.add_argument("--slo-ms", type=float, default=4.0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    from topology import cpu_model, cpu_slug, parse_cpu_list, physical_gpu_index, rebuild_layout
    from controller import AimdController
    from config import ControllerConfig

    logical = 0
    if str(args.device).startswith("cuda:") and str(args.device).split(":")[1].isdigit():
        logical = int(str(args.device).split(":")[1])
    layout = rebuild_layout(physical_gpu_index(logical), n_serve=4)
    serve = parse_cpu_list(layout["serve"])
    os.sched_setaffinity(0, set(serve))
    os.environ["OMP_NUM_THREADS"] = str(max(len(serve), 1))
    import torch

    from bench_interference import Server

    class _Args:
        device = args.device
        batch = 8
        new_tokens = 32
        cands = 512
        kv_len = 2048
        table_rows = 2 << 20
        uva = True
        host_kv_users = 0
        kv_swapin_frac = 0.15
        serve_threads = max(len(serve), 1)

    server = Server(_Args(), torch)
    max_w = max(int(layout["disjoint"]["threads"]), 2)
    ctl = AimdController(
        ControllerConfig(
            slo_ms=args.slo_ms,
            aimd_high=0.8,
            window_s=1.0,
            max_workers=max_w,
            min_workers=1,
        )
    )
    ctl.workers = max_w
    t0 = time.perf_counter()
    switch = t0 + args.seconds * 0.45
    log = []
    i = 0
    while time.perf_counter() - t0 < args.seconds:
        qps = args.low_qps if time.perf_counter() < switch else args.high_qps
        row = server.iteration(i, None, "uva")
        i += 1
        now = time.perf_counter() - t0
        ctl.observe(row["e2e"])
        workers, gbps = ctl.step(now)
        if i % 20 == 0:
            log.append(
                {
                    "t": now,
                    "qps": qps,
                    "e2e_ms": row["e2e"],
                    "workers": workers,
                    "copy_gbps": gbps,
                    "window_p99": ctl.last.p99_ms,
                }
            )
        gap = 1.0 / qps
        time.sleep(max(0.0, gap - row["e2e"] / 1e3))
    payload = {
        "host": socket.gethostname(),
        "cpu_model": cpu_model(),
        "cpu_slug": cpu_slug(),
        "slo_ms": args.slo_ms,
        "low_qps": args.low_qps,
        "high_qps": args.high_qps,
        "layout": {"serve": layout["serve"], "disjoint": layout["disjoint"]},
        "trace": log,
    }
    out = args.out or os.path.join(HERE, "data", f"aimd_{payload['host']}_{payload['cpu_slug']}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", out, "points", len(log))


if __name__ == "__main__":
    main()
