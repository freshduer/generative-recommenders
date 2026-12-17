#!/usr/bin/env python3
"""Does the live CpuDensePipeline move GPU serve latency?

Answers the leftover channels after 'just bind cores and CPU-rebuild KV':

  1. start_workers() pins the *serve* thread onto rebuild cores
  2. same-process OMP/GIL vs a real rebuild process
  3. Green-KV H2D vs the serve H2D / copy engine
  4. Blue+Green page occupancy
  5. AIMD / _serving wiring
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q / 100.0 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarize(name: str, times: List[float]) -> Dict:
    return {
        "name": name,
        "n": len(times),
        "p50_ms": pct(times, 50),
        "p90_ms": pct(times, 90),
        "p99_ms": pct(times, 99),
        "mean_ms": float(sum(times) / max(len(times), 1)),
    }


def compact(cpus) -> str:
    from topology import compact_cpus

    return compact_cpus(cpus)


def worker_main(args) -> None:
    os.sched_setaffinity(0, set(int(c) for c in args.cpus.split(",") if c))
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    from config import ModelConfig
    from cpu_kernels.prefill import CpuHstuStack

    cfg = ModelConfig(
        layers=2, heads=2, head_dim=32, embedding_dim=64, max_len=args.hist_len
    )
    stack = CpuHstuStack.random(cfg, seed=3)
    x = torch.randn(args.hist_len, cfg.embedding_dim)
    stop = {"f": False}

    def _term(_s, _f):
        stop["f"] = True

    signal.signal(signal.SIGTERM, _term)
    open(args.ready, "w").close()
    n = 0
    t0 = time.perf_counter()
    while not stop["f"]:
        stack.prefill(x, [args.hist_len], prefer="auto")
        n += 1
    dt = max(time.perf_counter() - t0, 1e-9)
    with open(args.stats, "w") as handle:
        json.dump({"users": n, "users_per_s": n / dt, "cpus": args.cpus}, handle)


def spawn_rebuild(cpus: List[int], threads: int, hist: int, tag: str) -> Dict:
    ready = f"/dev/shm/cdu_pipe_ready_{tag}"
    stats = f"/dev/shm/cdu_pipe_stats_{tag}.json"
    for path in (ready, stats):
        if os.path.exists(path):
            os.remove(path)
    cmd = [
        sys.executable,
        "-u",
        os.path.abspath(__file__),
        "--role",
        "rebuild",
        "--cpus",
        ",".join(str(c) for c in cpus),
        "--threads",
        str(threads),
        "--hist-len",
        str(hist),
        "--ready",
        ready,
        "--stats",
        stats,
    ]
    log = f"/tmp/cdu_pipe_{tag}.log"
    with open(log, "w") as handle:
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    while not os.path.exists(ready):
        if proc.poll() is not None or time.time() > deadline:
            err = open(log).read()[-400:] if os.path.exists(log) else ""
            raise RuntimeError(f"rebuild failed: {err}")
        time.sleep(0.05)
    os.remove(ready)
    return {"proc": proc, "stats": stats, "log": log}


def stop_rebuild(handle: Dict) -> Dict:
    handle["proc"].send_signal(signal.SIGTERM)
    try:
        handle["proc"].wait(timeout=20)
    except subprocess.TimeoutExpired:
        handle["proc"].kill()
        handle["proc"].wait()
    try:
        with open(handle["stats"]) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {"error": "no stats"}


def smoke_wiring() -> Dict:
    from config import IsolationConfig, ModelConfig, PipelineConfig
    from pipeline import CpuDensePipeline

    saved = os.sched_getaffinity(0)
    cfg = PipelineConfig(
        model=ModelConfig(layers=2, heads=2, head_dim=16, embedding_dim=32, max_len=64),
        isolation=IsolationConfig(cpu_threads=4, reserve_serve_cores=4, pin_numa_node=0),
    )
    pipe = CpuDensePipeline(cfg, device="cpu")
    for user in range(8):
        pipe.observe(user, 32, 0.1 * user)
    pipe.publish(1.0)
    before = sorted(os.sched_getaffinity(0))
    pipe.start_workers(1)
    after = sorted(os.sched_getaffinity(0))
    time.sleep(0.3)
    snap = pipe.snapshot()
    serving_flag = bool(pipe._serving)
    pipe.controller.observe(0.0)
    pipe.controller.step(2.0)
    aimd_after_zero = {
        "workers": pipe.controller.workers,
        "copy_gbps": pipe.controller.copy_gbps,
        "last_p99": pipe.controller.last.p99_ms,
    }
    for _ in range(16):
        pipe.controller.observe(40.0)
    pipe.controller.step(4.0)
    aimd_after_real = {
        "workers": pipe.controller.workers,
        "copy_gbps": pipe.controller.copy_gbps,
        "last_p99": pipe.controller.last.p99_ms,
    }
    pipe.stop_workers()
    os.sched_setaffinity(0, saved)
    return {
        "affinity_before": compact(before),
        "affinity_after_start_workers": compact(after),
        "serve_thread_stolen": before != after,
        "serving_flag": serving_flag,
        "pinned_cpus": compact(pipe._pinned),
        "rebuilt": snap["rebuilt"],
        "published": snap["published"],
        "aimd_after_observe_zero": aimd_after_zero,
        "aimd_after_real_latency": aimd_after_real,
    }


def smoke_hbm(device) -> Dict:
    import torch

    from config import ModelConfig
    from kv_pages import BlockTable, UserRecord, VersionTag

    cfg = ModelConfig()
    pages = BlockTable(cfg, device, torch.bfloat16, hbm_pages=2048, host_pages=2048)
    page_bytes = cfg.page_tokens * cfg.width * 2
    length = 1024
    need = (length + cfg.page_tokens - 1) // cfg.page_tokens
    users = 80
    blue_ok = green_ok = 0
    first_fail = None
    for user in range(users):
        blue = pages.alloc_pages(length, "gpu")
        if blue is None:
            first_fail = first_fail or f"blue user {user}"
            break
        pages.blue[user] = UserRecord(
            user, 0, length, length, "gpu", blue, VersionTag(0, 0, 0)
        )
        blue_ok += 1
        green = pages.alloc_pages(length, "gpu")
        if green is None:
            first_fail = first_fail or f"green user {user}"
            break
        pages.submit_flip(
            UserRecord(user, 1, length, length, "gpu", green, VersionTag(1, 0, 1))
        )
        pages.apply_flips()
        green_ok += 1
    return {
        "page_kib": page_bytes / 1024.0,
        "pages_per_user": need,
        "hbm_pages": pages.hbm.n_pages,
        "blue_users": blue_ok,
        "green_users": green_ok,
        "free_after": pages.hbm.free_count(),
        "reclaimed": pages.reclaimed,
        "first_fail": first_fail,
        "dual_occupancy_blocks_alloc": first_fail is not None,
    }


def serve_main(args) -> None:
    import torch

    from commit import AsyncCommitter
    from config import IsolationConfig, ModelConfig, PipelineConfig
    from cpu_kernels.prefill import set_cpu_threads
    from gpu_serve import GpuInference, harvest_serve
    from kv_pages import BlockTable
    from pipeline import CpuDensePipeline
    from topology import rebuild_layout

    if not torch.cuda.is_available():
        print("no cuda")
        return

    layout = rebuild_layout(0, n_serve=4)
    serve_cpus = layout["serve_list"]
    local_rebuild = [int(c) for c in layout["disjoint"]["cpus"].split(",") if c]
    if "-" in (layout["disjoint"]["cpus"] or ""):
        from topology import parse_cpu_list

        local_rebuild = parse_cpu_list(layout["disjoint"]["cpus"])
    remote = []
    if layout["remote"]["cpus"]:
        from topology import parse_cpu_list

        remote = parse_cpu_list(layout["remote"]["cpus"])
    shared = []
    if layout["shared"]["cpus"]:
        from topology import parse_cpu_list

        shared = parse_cpu_list(layout["shared"]["cpus"])

    print("layout", json.dumps({k: layout[k] for k in ("serve", "disjoint", "remote", "llc_groups")}))
    wiring = smoke_wiring()
    print("wiring", json.dumps(wiring), flush=True)

    saved = os.sched_getaffinity(0)
    os.sched_setaffinity(0, set(serve_cpus))
    set_cpu_threads(len(serve_cpus))
    torch.set_num_threads(len(serve_cpus))

    cfg = ModelConfig(layers=2, heads=4, head_dim=64, embedding_dim=256, max_len=256)
    iso = IsolationConfig(
        serve_batch=8,
        ring_slots=8,
        cpu_threads=8,
        reserve_serve_cores=4,
        pin_numa_node=layout["numa"],
        pcie_gbps=2.0,
    )
    print("building GpuInference", flush=True)
    server = GpuInference(cfg, iso, device=args.device)
    hbm = smoke_hbm(server.device)
    print("hbm", json.dumps(hbm), flush=True)

    pages = BlockTable(cfg, server.device, server.dtype, hbm_pages=1024, host_pages=1024)
    committer = AsyncCommitter(server.device, cfg, iso, pages, pages=pages, max_len=256)
    host_blob = torch.randn(256, cfg.width, dtype=committer.dtype)
    try:
        host_blob = host_blob.pin_memory()
    except RuntimeError:
        pass
    seq = [0]

    def copy_fn_bulk() -> None:
        committer.poll()
        pages.apply_flips()
        if committer.pending() == 0:
            committer.submit(seq[0] % 512, 1, 256, host_blob=host_blob)
            seq[0] += 1

    rows = []

    def run_phase(name: str, **kw) -> Dict:
        print("phase", name, flush=True)
        os.sched_setaffinity(0, set(serve_cpus))
        torch.set_num_threads(len(serve_cpus))
        times = harvest_serve(
            server,
            seconds=args.seconds,
            epoch="blue",
            open_loop_qps=args.qps,
            **kw,
        )
        row = summarize(name, times)
        print(row, flush=True)
        rows.append(row)
        torch.cuda.synchronize(server.device)
        time.sleep(0.15)
        return row

    run_phase("serve-only")
    run_phase("gpu-bg", bg="gpu")

    pipe_cfg = PipelineConfig(model=cfg, isolation=iso, device=args.device)
    pipe = CpuDensePipeline(pipe_cfg, device=args.device)
    for user in range(48):
        pipe.observe(user, 128, 0.05 * user)
        pipe.users[user].tokens = torch.randn(128, cfg.embedding_dim)
    pipe.publish(1.0)
    aff0 = sorted(os.sched_getaffinity(0))
    pipe.start_workers(1)
    aff1 = sorted(os.sched_getaffinity(0))
    print(
        "start_workers affinity",
        compact(aff0),
        "->",
        compact(aff1),
        "pinned",
        compact(pipe._pinned),
        flush=True,
    )
    row = run_phase("pipeline-as-is")
    row["affinity_before"] = compact(aff0)
    row["affinity_after"] = compact(aff1)
    row["serve_thread_stolen"] = aff0 != aff1
    row["pipeline"] = pipe.snapshot()
    pipe.stop_workers()
    os.sched_setaffinity(0, set(serve_cpus))
    torch.set_num_threads(len(serve_cpus))

    handle = spawn_rebuild(local_rebuild[:8] or serve_cpus, 8, 96, f"{os.getpid()}_local")
    run_phase("proc-local-socket")
    row = rows[-1]
    row["worker"] = stop_rebuild(handle)

    if remote:
        handle = spawn_rebuild(remote[:8], 8, 96, f"{os.getpid()}_remote")
        run_phase("proc-remote-socket")
        rows[-1]["worker"] = stop_rebuild(handle)
    else:
        print("skip proc-remote-socket (no remote cpus)", flush=True)

    handle = spawn_rebuild(local_rebuild[:8] or serve_cpus, 8, 96, f"{os.getpid()}_copy")
    run_phase("proc-local+h2d", copy_fn=copy_fn_bulk)
    rows[-1]["worker"] = stop_rebuild(handle)
    rows[-1]["copy_published"] = committer.published

    if shared:
        handle = spawn_rebuild(shared[:8], 8, 96, f"{os.getpid()}_naive")
        run_phase("naive-shared+h2d", copy_fn=copy_fn_bulk)
        rows[-1]["worker"] = stop_rebuild(handle)

    base = next(r for r in rows if r["name"] == "serve-only")
    for row in rows:
        row["p50_delta_ms"] = row["p50_ms"] - base["p50_ms"]
        row["p99_delta_ms"] = row["p99_ms"] - base["p99_ms"]

    payload = {
        "schema": "cpu-dense-pipeline-impact-v1",
        "host": os.uname().nodename,
        "device": torch.cuda.get_device_name(server.device),
        "layout": layout,
        "wiring": wiring,
        "hbm": hbm,
        "seconds": args.seconds,
        "qps": args.qps,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", args.out, flush=True)
    print("=== deltas vs serve-only ===", flush=True)
    for row in rows:
        print(
            f"  {row['name']:22s} p50 {row['p50_ms']:.3f} ({row['p50_delta_ms']:+.3f})  "
            f"p99 {row['p99_ms']:.3f} ({row['p99_delta_ms']:+.3f})",
            flush=True,
        )
    os.sched_setaffinity(0, saved)
    os._exit(0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", default="serve", choices=["serve", "rebuild"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--qps", type=float, default=400.0)
    p.add_argument(
        "--out",
        default=os.path.join(HERE, "data", "pipeline_impact_gpu13.json"),
    )
    p.add_argument("--cpus", default="")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--hist-len", type=int, default=96)
    p.add_argument("--ready", default="")
    p.add_argument("--stats", default="")
    args = p.parse_args()
    if args.role == "rebuild":
        worker_main(args)
    else:
        serve_main(args)


if __name__ == "__main__":
    main()
