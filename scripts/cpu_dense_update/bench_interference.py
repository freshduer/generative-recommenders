#!/usr/bin/env python3
"""Breakdown of how CPU Green-KV rebuild interferes with GPU inference.

Serve process (pinned to a few GPU-local cores) runs a realistic request path:

  CPU gather   : item embeddings from a host-DRAM table into a pinned stage
  xfer         : H2D of the stage (or GPU-side UVA gather straight from host)
  gpu          : captured HSTU-like ranker over HBM-resident KV

Background interferers run as *separate processes* (own OMP pool, own
cpuset, own scheduling class), the way a production rebuild must run:

  rebuild      : history gather + CPU HSTU prefill + pack into a shared ring
  membw        : pure DRAM streaming, to separate bandwidth from compute
  copy         : Green-KV H2D from the shared ring, issued by a copy thread
                 inside the serve process (bulk / burst / paced / slotted)

Each scenario reports per-stage latency so the inflation can be attributed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Dict, List, Optional

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

host_copy = None  # cpu_kernels.host_copy, imported after affinity is set


def parse_cpus(text: str) -> List[int]:
    cpus: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def set_sched(kind: str) -> None:
    if kind == "idle":
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    elif kind == "nice":
        os.nice(19)


def pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = q / 100.0 * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


def skewed_ids(torch, n: int, rows: int, gen) -> "torch.Tensor":
    # P(id < 0.1% of rows) ~= 10%: hot head plus a long DRAM-resident tail.
    return (torch.rand(n, generator=gen) ** 3 * rows).long().clamp_(max=rows - 1)


# --------------------------------------------------------------------------
# Background worker processes
# --------------------------------------------------------------------------


class _Stop:
    flag = False


def _on_term(_sig, _frm) -> None:
    _Stop.flag = True


def worker_main(args) -> None:
    os.sched_setaffinity(0, set(parse_cpus(args.cpus)))
    set_sched(args.sched)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    signal.signal(signal.SIGTERM, _on_term)
    stats: Dict[str, float] = {"role": args.role, "cpus": args.cpus, "threads": args.threads}

    if args.role == "membw":
        from cpu_kernels import host_copy

        n = 128 << 20  # 512 MiB fp32 per buffer
        src = torch.ones(n)
        dst = torch.empty(n)
        host_copy.copy(dst, src, False, args.threads)
        open(args.ready, "w").close()
        t0 = time.perf_counter()
        moved = 0
        while not _Stop.flag:
            host_copy.copy(dst, src, False, args.threads)
            moved += 2 * n * 4
        dt = time.perf_counter() - t0
        stats["gbps"] = moved / dt / 1e9
    else:
        from config import ModelConfig
        from cpu_kernels.prefill import CpuHstuStack

        cfg = ModelConfig()
        width = cfg.width
        hist = args.hist_len
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        rows = args.table_rows
        table = torch.empty(rows, cfg.embedding_dim, dtype=torch.bfloat16)
        table.fill_(0.01)
        stack = CpuHstuStack.random(cfg, seed=2, compute_dtype=dtype)
        ring = torch.from_file(
            args.ring, shared=True, size=args.ring_slots * hist * width, dtype=torch.bfloat16
        ).view(args.ring_slots, hist, width)
        gen = torch.Generator().manual_seed(os.getpid())
        x = table[skewed_ids(torch, hist, rows, gen)].float()
        stack.prefill_blob(x, [hist], last_layer_kv_only=True, dtype=torch.bfloat16)
        if args.pack == "nt":
            from cpu_kernels import host_copy

            def pack(dst, src):
                host_copy.copy(dst, src, True, args.threads)

        else:

            def pack(dst, src):
                dst.copy_(src)

        open(args.ready, "w").close()
        acc = {"gather_ms": 0.0, "prefill_ms": 0.0, "pack_ms": 0.0}
        users = 0
        t_start = time.perf_counter()
        while not _Stop.flag:
            t0 = time.perf_counter()
            ids = skewed_ids(torch, hist, rows, gen)
            x = torch.index_select(table, 0, ids).float()
            t1 = time.perf_counter()
            _, blob = stack.prefill_blob(x, [hist], last_layer_kv_only=True, dtype=torch.bfloat16)
            t2 = time.perf_counter()
            pack(ring[users % args.ring_slots], blob.view(hist, width))
            t3 = time.perf_counter()
            acc["gather_ms"] += (t1 - t0) * 1e3
            acc["prefill_ms"] += (t2 - t1) * 1e3
            acc["pack_ms"] += (t3 - t2) * 1e3
            users += 1
        dt = time.perf_counter() - t_start
        stats["users"] = users
        stats["users_per_s"] = users / dt
        stats["kv_gbps"] = users * hist * width * 2 / dt / 1e9
        for key, val in acc.items():
            stats[key] = val / max(users, 1)
    with open(args.stats, "w") as handle:
        json.dump(stats, handle)


def spawn_worker(role: str, spec: Dict, common: Dict, tag: str) -> Dict:
    ready = f"/dev/shm/cdu_ready_{tag}"
    statf = f"/dev/shm/cdu_stats_{tag}.json"
    for path in (ready, statf):
        if os.path.exists(path):
            os.remove(path)
    cmd = [
        sys.executable,
        "-u",
        os.path.abspath(__file__),
        "--role",
        role,
        "--cpus",
        spec["cpus"],
        "--threads",
        str(spec["threads"]),
        "--sched",
        spec.get("sched", "normal"),
        "--dtype",
        spec.get("dtype", "fp32"),
        "--pack",
        spec.get("pack", "plain"),
        "--hist-len",
        str(common["hist_len"]),
        "--table-rows",
        str(common["rebuild_rows"]),
        "--ring",
        common["ring"],
        "--ring-slots",
        str(common["ring_slots"]),
        "--ready",
        ready,
        "--stats",
        statf,
    ]
    logf = f"/tmp/cdu_worker_{tag}.log"
    last_err = ""
    for attempt in range(3):
        for path in (ready, statf):
            if os.path.exists(path):
                os.remove(path)
        with open(logf, "w") as handle:
            proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT)
        deadline = time.time() + 240
        while not os.path.exists(ready):
            if proc.poll() is not None or time.time() > deadline:
                try:
                    last_err = open(logf).read()[-800:]
                except OSError:
                    last_err = f"exit {proc.poll()}"
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                break
            time.sleep(0.1)
        else:
            os.remove(ready)
            return {"proc": proc, "stats": statf, "role": role, "log": logf}
        time.sleep(1.0)
    raise RuntimeError(f"worker {role} failed to start: {last_err}")


def stop_worker(handle: Dict) -> Dict:
    proc = handle["proc"]
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    try:
        with open(handle["stats"]) as fh:
            stats = json.load(fh)
        os.remove(handle["stats"])
        return stats
    except (OSError, ValueError):
        return {"role": handle["role"], "error": "no stats"}


# --------------------------------------------------------------------------
# Serve process
# --------------------------------------------------------------------------


def _cudart():
    import glob

    import torch

    libs = glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libcudart*.so*"))
    return ctypes.CDLL(libs[0] if libs else "libcudart.so")


def host_register(tensor) -> int:
    lib = _cudart()
    nbytes = tensor.numel() * tensor.element_size()
    rc = lib.cudaHostRegister(ctypes.c_void_p(tensor.data_ptr()), ctypes.c_size_t(nbytes), ctypes.c_uint(2))
    if rc != 0:
        raise RuntimeError(f"cudaHostRegister rc={rc}")
    dptr = ctypes.c_void_p()
    rc = lib.cudaHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(tensor.data_ptr()), ctypes.c_uint(0))
    if rc != 0:
        raise RuntimeError(f"cudaHostGetDevicePointer rc={rc}")
    return int(dptr.value)


def uva_view(torch, dptr: int, shape, device):
    """CUDA tensor aliasing host-registered memory (reads go over PCIe)."""

    class _CAI:
        __cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": "<i2",
            "data": (dptr, False),
            "version": 3,
            "strides": None,
        }

    return torch.as_tensor(_CAI(), device=device).view(torch.bfloat16)


def _gpu_elem_dtype(torch, device) -> "torch.dtype":
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


class GpuUtilSampler:
    """nvidia-smi GPU util while harvest runs. One sample ~every 0.4 s."""

    def __init__(self) -> None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        self.index = vis if vis else "0"
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[float] = []

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            str(self.index),
                            "--query-gpu=utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=2,
                    )
                    self.samples.append(float(out.strip().splitlines()[0]))
                except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                    pass
                self._stop.wait(0.4)

        self._thread = threading.Thread(target=loop, daemon=True, name="gpu-util")
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples:
            return {"gpu_util_p50": 0.0, "gpu_util_mean": 0.0, "gpu_util_n": 0}
        return {
            "gpu_util_p50": pct(self.samples, 50),
            "gpu_util_mean": sum(self.samples) / len(self.samples),
            "gpu_util_n": len(self.samples),
        }


class Ranker:
    """HSTU-like ranker: B users x M query tokens attend to L cached tokens."""

    def __init__(self, torch, cfg, batch: int, m_tokens: int, kv_len: int, device) -> None:
        import torch.nn.functional as F

        self.torch, self.F = torch, F
        d, h, hd = cfg.embedding_dim, cfg.heads, cfg.head_dim
        dt = _gpu_elem_dtype(torch, device)
        self.cfg, self.B, self.M = cfg, batch, m_tokens
        self.w_uvqk = [torch.randn(d, 4 * h * hd, device=device, dtype=dt) * 0.02 for _ in range(cfg.layers)]
        self.w_out = [torch.randn(h * hd, d, device=device, dtype=dt) * 0.02 for _ in range(cfg.layers)]
        self.k = [torch.randn(batch, h, kv_len, hd, device=device, dtype=dt) for _ in range(cfg.layers)]
        self.v = [torch.randn(batch, h, kv_len, hd, device=device, dtype=dt) for _ in range(cfg.layers)]
        self.x = torch.zeros(batch * m_tokens, d, device=device, dtype=dt)
        self.score = torch.zeros(batch * m_tokens, device=device, dtype=dt)

    def forward(self) -> None:
        torch, F = self.torch, self.F
        cfg, B, M = self.cfg, self.B, self.M
        h, hd = cfg.heads, cfg.head_dim
        x = self.x
        for layer in range(cfg.layers):
            uvqk = F.layer_norm(x, (x.shape[-1],)) @ self.w_uvqk[layer]
            u, _, q, _ = uvqk.split(h * hd, dim=1)
            q = q.view(B, M, h, hd).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, self.k[layer], self.v[layer])
            attn = attn.transpose(1, 2).reshape(B * M, h * hd)
            x = x + (F.silu(u) * attn) @ self.w_out[layer]
        self.score.copy_(x[:, 0])


class GreenCopier:
    """Green-KV H2D from the shared ring into fresh HBM pages.

    bulk   : one cudaMemcpyAsync per finished user blob
    burst  : one op per 64-token page, all pages of a user back-to-back
    paced  : one page at a time, spaced by the byte budget
    slotted: pages are enqueued by the serve loop right after its own H2D,
             gated on that H2D's event, sized to fit the GPU compute window
    """

    def __init__(
        self,
        torch,
        src,
        device,
        mode: str,
        gbps: float,
        page_tokens: int,
        slot_pages: int,
        core: Optional[int] = None,
    ) -> None:
        self.torch = torch
        self.src = src  # [slots, L, width] pinned/registered host
        self.mode = mode
        self.gbps = gbps
        self.core = core
        slots, hist, width = src.shape
        self.hist, self.width, self.slots = hist, width, slots
        self.page_tokens = page_tokens
        self.pages_per_user = (hist + page_tokens - 1) // page_tokens
        self.page_bytes = page_tokens * width * 2
        self.user_bytes = hist * width * 2
        self.arena_users = 16
        self.dst = torch.empty(self.arena_users, hist, width, device=device, dtype=torch.bfloat16)
        self.stream = torch.cuda.Stream(device=device, priority=0)
        self.slot_pages = slot_pages
        self.bytes = 0
        self.ops = 0
        self.skipped_slots = 0
        self._credit = 0.0
        self._last = time.perf_counter()
        self._cursor = 0  # page cursor for paced / slotted
        self._pending = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.perf_counter()

    def _page(self, index: int):
        user, page = divmod(index, self.pages_per_user)
        lo = page * self.page_tokens
        hi = min(lo + self.page_tokens, self.hist)
        src = self.src[user % self.slots, lo:hi]
        dst = self.dst[user % self.arena_users, lo:hi]
        return src, dst, (hi - lo) * self.width * 2

    def _refill(self) -> None:
        now = time.perf_counter()
        self._credit = min(self._credit + (now - self._last) * self.gbps * 1e9, 4 * self.user_bytes)
        self._last = now

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._last = self._t0
        if self.mode.startswith("slotted"):
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="green-copy")
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.stream.synchronize()
        dt = time.perf_counter() - self._t0
        return {
            "mode": self.mode,
            "core": self.core,
            "target_gbps": self.gbps,
            "achieved_gbps": self.bytes / max(dt, 1e-9) / 1e9,
            "ops": self.ops,
            "skipped_slots": self.skipped_slots,
        }

    def _wait(self, event) -> None:
        while not event.query():
            if self._stop.is_set():
                return
            time.sleep(0.0002)

    def _loop(self) -> None:
        torch = self.torch
        if self.core is not None:
            os.sched_setaffinity(0, {self.core})  # this thread only
        user = 0
        while not self._stop.is_set():
            self._refill()
            need = self.user_bytes if self.mode in ("bulk", "burst") else self.page_bytes
            if self._credit < need:
                time.sleep(max((need - self._credit) / (self.gbps * 1e9), 0.0002))
                continue
            with torch.cuda.stream(self.stream):
                if self.mode == "bulk":
                    self.dst[user % self.arena_users].copy_(self.src[user % self.slots], non_blocking=True)
                    self.ops += 1
                elif self.mode == "burst":
                    for page in range(self.pages_per_user):
                        src, dst, _ = self._page(user * self.pages_per_user + page)
                        dst.copy_(src, non_blocking=True)
                        self.ops += 1
                else:
                    src, dst, _ = self._page(self._cursor)
                    dst.copy_(src, non_blocking=True)
                    self._cursor += 1
                    self.ops += 1
                event = torch.cuda.Event()
                event.record(self.stream)
            self._credit -= need
            self.bytes += need
            user += 1
            self._wait(event)

    def on_serve_iteration(self, h2d_done) -> None:
        """Slotted mode: serve thread calls this after enqueueing its own H2D."""
        torch = self.torch
        if self._pending is not None and not self._pending.query():
            self.skipped_slots += 1
            return
        self._refill()
        pages = min(int(self._credit // self.page_bytes), self.slot_pages)
        if pages <= 0:
            return
        self.stream.wait_event(h2d_done)
        with torch.cuda.stream(self.stream):
            end = self._cursor + pages
            while self._cursor < end:
                # Coalesce consecutive pages of one user into a single op.
                user, page = divmod(self._cursor, self.pages_per_user)
                run = min(end - self._cursor, self.pages_per_user - page)
                lo = page * self.page_tokens
                hi = min(lo + run * self.page_tokens, self.hist)
                self.dst[user % self.arena_users, lo:hi].copy_(
                    self.src[user % self.slots, lo:hi], non_blocking=True
                )
                nbytes = (hi - lo) * self.width * 2
                self._cursor += run
                self._credit -= nbytes
                self.bytes += nbytes
                self.ops += 1
            event = torch.cuda.Event()
            event.record(self.stream)
        self._pending = event


class Server:
    def __init__(self, args, torch) -> None:
        from config import ModelConfig

        self.torch = torch
        self.args = args
        self.device = torch.device(args.device)
        torch.cuda.set_device(self.device)
        cfg = ModelConfig()
        self.cfg = cfg
        self.B = args.batch
        self.M = args.new_tokens + args.cands
        self.rows = args.table_rows
        n_tok = self.B * self.M
        elem = _gpu_elem_dtype(torch, self.device)
        t0 = time.time()
        self.table = torch.empty(self.rows, cfg.embedding_dim, dtype=elem)
        self.table.fill_(0.01)
        print(f"[serve] table {self.table.numel() * 2 / 2**30:.1f} GiB {elem} in {time.time() - t0:.1f}s", flush=True)
        self.uva = None
        if args.uva:
            torch.zeros(1, device=self.device)  # create a context before mapping host memory
            t0 = time.time()
            try:
                dptr = host_register(self.table)
                self.uva = uva_view(torch, dptr, self.table.shape, self.device)
                print(f"[serve] registered table for UVA in {time.time() - t0:.1f}s", flush=True)
            except RuntimeError as exc:
                print(f"[serve] UVA register failed ({exc}); torch/NT gather only", flush=True)
                args.uva = False
        self.stage = torch.empty(n_tok, cfg.embedding_dim, dtype=elem).pin_memory()
        gen = torch.Generator().manual_seed(0)
        self.id_pool = [skewed_ids(torch, n_tok, self.rows, gen) for _ in range(64)]
        self.id_pool_pinned = [ids.pin_memory() for ids in self.id_pool]
        self.ids_dev = torch.empty(n_tok, dtype=torch.long, device=self.device)
        self.ranker = Ranker(torch, cfg, self.B, self.M, args.kv_len, self.device)
        self.host_kv = None
        n_host_kv = int(args.host_kv_users)
        if n_host_kv <= 0 and float(getattr(args, "kv_swapin_frac", 0.0)) > 0:
            n_host_kv = 4
        if n_host_kv > 0:
            per = args.kv_len * cfg.width
            self.host_kv = torch.empty(n_host_kv, per, dtype=elem).pin_memory()
            self.dev_kv = torch.empty(n_host_kv, per, dtype=elem, device=self.device)
        self.stream = torch.cuda.Stream(device=self.device, priority=-1)
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.ranker.forward()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.ranker.forward()
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        self.copy_stream = torch.cuda.Stream(device=self.device, priority=0)
        self.x_buf = [self.ranker.x, torch.zeros_like(self.ranker.x)]
        self.stage_buf = [self.stage, torch.empty_like(self.stage).pin_memory()]
        self.serve_graphs = [self.graph]
        saved_x = self.ranker.x
        self.ranker.x = self.x_buf[1]
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.ranker.forward()
        self.stream.synchronize()
        graph1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph1, stream=self.stream):
            self.ranker.forward()
        self.serve_graphs.append(graph1)
        self.ranker.x = saved_x
        print("[serve] overlap buffers: copy stream + 2-slot x/stage graphs", flush=True)

    def iteration(self, i: int, copier: Optional[GreenCopier], gather: str) -> Dict[str, float]:
        torch = self.torch
        ids = self.id_pool[i % len(self.id_pool)]
        t0 = time.perf_counter()
        if gather == "torch":
            torch.index_select(self.table, 0, ids, out=self.stage)
        elif gather == "nt":
            host_copy.gather_rows(self.table, ids, self.stage, True, self.args.serve_threads)
        t1 = time.perf_counter()
        ev0, ev1, ev2 = self.ev
        with torch.cuda.stream(self.stream):
            ev0.record(self.stream)
            if gather != "uva":
                self.ranker.x.copy_(self.stage, non_blocking=True)
            else:
                self.ids_dev.copy_(self.id_pool_pinned[i % len(self.id_pool)], non_blocking=True)
                torch.index_select(self.uva, 0, self.ids_dev, out=self.ranker.x)
            if self.host_kv is not None and (i % 100) < int(100 * max(getattr(self.args, "kv_swapin_frac", 0.0), 0.0)):
                self.dev_kv[0].copy_(self.host_kv[0], non_blocking=True)
            ev1.record(self.stream)
            if copier is not None and copier.mode == "slotted-prelaunch":
                copier.on_serve_iteration(ev1)
            self.graph.replay()
            ev2.record(self.stream)
            # Enqueue Green pages only after the graph launch: host-side issue
            # cost then overlaps GPU compute instead of delaying the replay.
            if copier is not None and copier.mode == "slotted":
                copier.on_serve_iteration(ev1)
        self.stream.synchronize()
        t2 = time.perf_counter()
        xfer = ev0.elapsed_time(ev1)
        gpu = ev1.elapsed_time(ev2)
        e2e = (t2 - t0) * 1e3
        return {
            "e2e": e2e,
            "cpu_gather": (t1 - t0) * 1e3,
            "xfer": xfer,
            "gpu": gpu,
            "host_other": max(e2e - (t1 - t0) * 1e3 - xfer - gpu, 0.0),
        }

    def harvest(self, seconds: float, qps: float, copier, gather: str) -> Dict:
        if getattr(self.args, "overlap", False):
            return self.harvest_overlap(seconds, copier, gather)
        rows: List[Dict[str, float]] = []
        gap = (1.0 / qps) if qps and qps > 0 else 0.0
        wall0 = time.perf_counter()
        nxt = wall0
        i = 0
        sampler = GpuUtilSampler()
        sampler.start()
        while time.perf_counter() - wall0 < seconds:
            now = time.perf_counter()
            if gap and now < nxt:
                time.sleep(nxt - now)
            rows.append(self.iteration(i, copier, gather))
            i += 1
            if gap:
                nxt += gap
                if nxt < time.perf_counter() - 4 * gap:
                    nxt = time.perf_counter()
        util = sampler.stop()
        dt = max(time.perf_counter() - wall0, 1e-9)
        return self._summarize_harvest(rows, dt, util)

    def harvest_overlap(self, seconds: float, copier, gather: str, depth: int = 2) -> Dict:
        """Keep the ranker busy: H2D on a copy stream overlaps the previous graph.

        Slot 0/1 double-buffer stage and ranker.x so the next gather/H2D cannot
        race the in-flight graph. Closed-loop; GPU util should sit near 100%.
        """
        torch = self.torch
        depth = min(max(int(depth), 1), len(self.serve_graphs))
        slots = [
            {
                "ev0": torch.cuda.Event(enable_timing=True),
                "ev1": torch.cuda.Event(enable_timing=True),
                "evg0": torch.cuda.Event(enable_timing=True),
                "evg1": torch.cuda.Event(enable_timing=True),
            }
            for _ in range(depth)
        ]
        pending: deque = deque()
        rows: List[Dict[str, float]] = []
        wall0 = time.perf_counter()
        i = 0
        sampler = GpuUtilSampler()
        sampler.start()

        def issue(idx: int) -> dict:
            slot = idx % depth
            rec = slots[slot]
            st = self.stage_buf[slot]
            ids = self.id_pool[idx % len(self.id_pool)]
            t0 = time.perf_counter()
            if gather == "torch":
                torch.index_select(self.table, 0, ids, out=st)
            elif gather == "nt":
                host_copy.gather_rows(self.table, ids, st, True, self.args.serve_threads)
            t1 = time.perf_counter()
            if gather == "uva":
                with torch.cuda.stream(self.stream):
                    rec["ev0"].record(self.stream)
                    self.ids_dev.copy_(self.id_pool_pinned[idx % len(self.id_pool)], non_blocking=True)
                    torch.index_select(self.uva, 0, self.ids_dev, out=self.x_buf[slot])
                    rec["ev1"].record(self.stream)
                    rec["evg0"].record(self.stream)
                    self.serve_graphs[slot].replay()
                    rec["evg1"].record(self.stream)
            else:
                with torch.cuda.stream(self.copy_stream):
                    rec["ev0"].record(self.copy_stream)
                    self.x_buf[slot].copy_(st, non_blocking=True)
                    if self.host_kv is not None and (idx % 100) < int(
                        100 * max(getattr(self.args, "kv_swapin_frac", 0.0), 0.0)
                    ):
                        self.dev_kv[0].copy_(self.host_kv[0], non_blocking=True)
                    rec["ev1"].record(self.copy_stream)
                    if copier is not None and copier.mode == "slotted-prelaunch":
                        copier.on_serve_iteration(rec["ev1"])
                with torch.cuda.stream(self.stream):
                    self.stream.wait_event(rec["ev1"])
                    rec["evg0"].record(self.stream)
                    self.serve_graphs[slot].replay()
                    rec["evg1"].record(self.stream)
                    if copier is not None and copier.mode == "slotted":
                        copier.on_serve_iteration(rec["ev1"])
            return {"slot": slot, "t0": t0, "t1": t1, **rec}

        def finish(item: dict) -> Dict[str, float]:
            item["evg1"].synchronize()
            t2 = time.perf_counter()
            gather_ms = (item["t1"] - item["t0"]) * 1e3
            xfer = item["ev0"].elapsed_time(item["ev1"])
            gpu = item["evg0"].elapsed_time(item["evg1"])
            e2e = (t2 - item["t0"]) * 1e3
            return {
                "e2e": e2e,
                "cpu_gather": gather_ms,
                "xfer": xfer,
                "gpu": gpu,
                "host_other": max(e2e - gather_ms - xfer - gpu, 0.0),
            }

        while True:
            timed_out = time.perf_counter() - wall0 >= seconds
            if not timed_out and len(pending) < depth:
                pending.append(issue(i))
                i += 1
                continue
            if pending:
                rows.append(finish(pending.popleft()))
                continue
            break

        util = sampler.stop()
        dt = max(time.perf_counter() - wall0, 1e-9)
        # First graphs are filling the pipeline; drop a short warmup.
        warm = min(max(len(rows) // 10, 8), max(len(rows) - 8, 0))
        return self._summarize_harvest(rows[warm:], dt, util)

    def _summarize_harvest(self, rows: List[Dict[str, float]], dt: float, util: Dict[str, float]) -> Dict:
        out: Dict[str, float] = {"n": len(rows), "achieved_qps": len(rows) / dt}
        out.update(util)
        if not rows:
            for key in ("e2e", "cpu_gather", "xfer", "gpu", "host_other"):
                out[f"{key}_mean"] = 0.0
                out[f"{key}_p50"] = 0.0
                out[f"{key}_p99"] = 0.0
            return out
        for key in ("e2e", "cpu_gather", "xfer", "gpu", "host_other"):
            vals = [r[key] for r in rows]
            out[f"{key}_mean"] = sum(vals) / len(vals)
            out[f"{key}_p50"] = pct(vals, 50)
            out[f"{key}_p99"] = pct(vals, 99)
        return out


# Defaults match GPU0 / NUMA0 on the 2-socket Xeon boxes (physical 0-31, SMT 64-95).
# serve_main() rewrites these from LLC groups + the Slurm cpuset.
SERVE = "0-3"
COPY_CORE = 4
R_DISJ = {"cpus": "8-31", "threads": 24}
R_SHARED = {"cpus": "0-23", "threads": 24}
R_SMT = {"cpus": "64-87", "threads": 24}
R_REMOTE = {"cpus": "40-63", "threads": 24}
R_DISJ8 = {"cpus": "8-15", "threads": 8}
R_SAME = {"cpus": "", "threads": 0}
R_OTHER = {"cpus": "8-31", "threads": 24}
LAYOUT: Dict = {}


def apply_cpu_layout(physical_gpu: int) -> Dict:
    """Serve stays in one L3/CCD; rebuild never shares that group or its SMT."""
    from topology import rebuild_layout

    global SERVE, COPY_CORE, R_DISJ, R_SHARED, R_SMT, R_REMOTE, R_DISJ8, R_SAME, R_OTHER, LAYOUT
    LAYOUT = rebuild_layout(int(physical_gpu), n_serve=4)
    SERVE = LAYOUT["serve"]
    COPY_CORE = int(LAYOUT["copy_core"])
    R_DISJ = dict(LAYOUT["disjoint"])
    R_DISJ8 = dict(LAYOUT["disjoint8"])
    R_SHARED = dict(LAYOUT["shared"])
    R_SMT = dict(LAYOUT["smt"])
    R_REMOTE = dict(LAYOUT["remote"])
    R_SAME = dict(LAYOUT["same_ccd_spec"])
    R_OTHER = dict(LAYOUT["other_ccd_spec"])
    return LAYOUT


def scenarios(copy_gbps: float) -> List[Dict]:
    def rb(spec, **kw):
        out = dict(spec)
        out.update(kw)
        return out

    def cp(mode, core=COPY_CORE, gbps=copy_gbps):
        return {"mode": mode, "gbps": gbps, "core": core}

    rows = [
        # A. where the rebuild runs (serve gathers with torch.index_select)
        {"name": "base", "gather": "torch"},
        {"name": "rb-shared", "gather": "torch", "rebuild": rb(R_SHARED)},
        {"name": "rb-shared-idle", "gather": "torch", "rebuild": rb(R_SHARED, sched="idle")},
        {"name": "rb-smt", "gather": "torch", "rebuild": rb(R_SMT)},
        {"name": "rb-disjoint", "gather": "torch", "rebuild": rb(R_DISJ)},
        {"name": "rb-disjoint-8t", "gather": "torch", "rebuild": rb(R_DISJ8)},
        {"name": "rb-disjoint-bf16", "gather": "torch", "rebuild": rb(R_DISJ, dtype="bf16")},
        {"name": "rb-same-ccd", "gather": "torch", "rebuild": rb(R_SAME)},
        {"name": "rb-other-ccd", "gather": "torch", "rebuild": rb(R_OTHER)},
        {"name": "rb-remote", "gather": "torch", "rebuild": rb(R_REMOTE)},
        {"name": "membw-disjoint", "gather": "torch", "membw": dict(R_DISJ)},
        {"name": "membw-disjoint-8t", "gather": "torch", "membw": dict(R_DISJ8)},
        # B. how Green KV reaches HBM
        {"name": "cp-bulk-sharedcore", "gather": "torch", "copy": cp("bulk", core=None)},
        {"name": "cp-bulk", "gather": "torch", "copy": cp("bulk")},
        {"name": "cp-burst", "gather": "torch", "copy": cp("burst")},
        {"name": "cp-paced", "gather": "torch", "copy": cp("paced")},
        {"name": "cp-slotted", "gather": "torch", "copy": cp("slotted", core=None)},
        {"name": "cp-bulk-0.2", "gather": "torch", "copy": cp("bulk", gbps=0.2)},
        {"name": "rb+cp-bulk", "gather": "torch", "rebuild": rb(R_DISJ), "copy": cp("bulk")},
        {"name": "rb-nt+cp-bulk", "gather": "torch", "rebuild": rb(R_DISJ, pack="nt"), "copy": cp("bulk")},
        # C. serve-side gather that is less exposed
        {"name": "nt-base", "gather": "nt"},
        {"name": "nt-rb-shared", "gather": "nt", "rebuild": rb(R_SHARED)},
        {"name": "nt-rb-disjoint", "gather": "nt", "rebuild": rb(R_DISJ)},
        {"name": "nt-membw", "gather": "nt", "membw": dict(R_DISJ)},
        {"name": "nt-cp-bulk", "gather": "nt", "copy": cp("bulk")},
        {"name": "uva-base", "gather": "uva"},
        {"name": "uva-rb-shared", "gather": "uva", "rebuild": rb(R_SHARED)},
        {"name": "uva-rb-disjoint", "gather": "uva", "rebuild": rb(R_DISJ)},
        {"name": "uva-membw", "gather": "uva", "membw": dict(R_DISJ)},
        {"name": "uva-cp-bulk", "gather": "uva", "copy": cp("bulk")},
        {"name": "uva-cp-slotted", "gather": "uva", "copy": cp("slotted", core=None)},
        # D. end to end
        {"name": "naive", "gather": "torch", "rebuild": rb(R_SHARED), "copy": cp("bulk", core=None)},
        {
            "name": "isolated-nt",
            "gather": "nt",
            "rebuild": rb(R_DISJ8, pack="nt"),
            "copy": cp("slotted", core=None),
        },
        {
            "name": "isolated-uva",
            "gather": "uva",
            "rebuild": rb(R_DISJ, pack="nt"),
            "copy": cp("slotted", core=None),
        },
    ]
    skip = set()
    if not R_SMT.get("cpus"):
        skip.add("rb-smt")
    if not R_REMOTE.get("cpus"):
        skip.add("rb-remote")
    if not R_SAME.get("cpus"):
        skip.add("rb-same-ccd")
    if not R_OTHER.get("cpus"):
        skip.add("rb-other-ccd")
    return [s for s in rows if s["name"] not in skip]


def followup_scenarios(copy_gbps: float) -> List[Dict]:
    """Slotted issue order fix + DRAM-bandwidth sensitivity sweep."""
    cp = {"mode": "slotted", "gbps": copy_gbps, "core": None}
    pre = {"mode": "slotted-prelaunch", "gbps": copy_gbps, "core": None}
    out = [
        {"name": "base", "gather": "torch"},
        {"name": "nt-base", "gather": "nt"},
        {"name": "uva-base", "gather": "uva"},
        {"name": "cp-slotted", "gather": "torch", "copy": cp},
        {"name": "nt-cp-slotted-prelaunch", "gather": "nt", "copy": pre},
        {"name": "nt-cp-slotted", "gather": "nt", "copy": cp},
        {"name": "uva-cp-slotted", "gather": "uva", "copy": cp},
        {
            "name": "isolated-nt",
            "gather": "nt",
            "rebuild": dict(R_DISJ8, pack="nt"),
            "copy": cp,
        },
        {
            "name": "isolated-uva",
            "gather": "uva",
            "rebuild": dict(R_DISJ, pack="nt"),
            "copy": cp,
        },
        {
            "name": "isolated-uva-remote",
            "gather": "uva",
            "rebuild": dict(R_REMOTE, pack="nt"),
            "copy": cp,
        },
    ]
    pool = parse_cpus(R_DISJ["cpus"])
    for threads in (2, 4, 8, min(24, max(len(pool), 2))):
        cpus = ",".join(str(c) for c in pool[:threads]) if pool else R_DISJ["cpus"]
        for gather, prefix in (("torch", ""), ("nt", "nt-"), ("uva", "uva-")):
            out.append(
                {
                    "name": f"{prefix}membw-{threads}t",
                    "gather": gather,
                    "membw": {"cpus": cpus, "threads": threads},
                }
            )
    if not R_REMOTE.get("cpus"):
        out = [s for s in out if "remote" not in s["name"]]
    return out


def _thread_grid(n: int, quick: bool = False, dense: bool = False) -> List[int]:
    n = max(int(n), 1)
    cap = min(n, 24)
    if quick:
        pts = [t for t in (8, cap) if t <= n]
        return pts or [cap]
    if dense:
        pts = [t for t in (2, 4, 8, 12, 16, 20) if t < cap]
        if cap not in pts:
            pts.append(cap)
        return pts
    pts = [t for t in (4, 8, 16) if t < cap]
    if cap not in pts:
        pts.append(cap)
    return pts


def _shares_llc(pool: List[int], serve_llc: set) -> bool:
    return bool(set(pool) & serve_llc)


def pressure_scenarios(copy_gbps: float, quick: bool = False, sat: bool = False) -> List[Dict]:
    """Max-speed rebuild vs serve gather / H2D, with and without isolation.

    Placements:
      nopolicy  — affinity is the whole cpuset; OS may land on serve cores.
      avoid     — leave the serve cores, ignore CCD/L3 (typical 'no scheduler').
      isolated  — other L3/CCD if it does not share serve's LLC, else remote socket.
    """
    from topology import allowed_cpus, compact_cpus, llc_groups, parse_cpu_list, physical_first

    allowed = allowed_cpus()
    serve = parse_cpu_list(SERVE)
    serve_set = set(serve)
    serve_llc: set = set()
    for group in llc_groups(allowed):
        if any(c in serve_set for c in group):
            serve_llc.update(group)

    nopolicy_pool = physical_first(allowed) or list(allowed)
    avoid_pool = [c for c in nopolicy_pool if c not in serve_set]
    other = parse_cpu_list(R_OTHER.get("cpus") or "")
    remote = parse_cpu_list(R_REMOTE.get("cpus") or "")
    disjoint = parse_cpu_list(R_DISJ.get("cpus") or "")
    if other and not _shares_llc(other, serve_llc):
        iso_pool = other
        iso_name = "isolated"
    elif remote:
        iso_pool = remote
        iso_name = "isolated"
    else:
        iso_pool = [c for c in disjoint if c not in serve_llc] or avoid_pool
        iso_name = "isolated"

    placements = {
        "nopolicy": nopolicy_pool,
        "avoid": avoid_pool or nopolicy_pool,
        iso_name: iso_pool or avoid_pool,
    }
    nopolicy_mask = compact_cpus(allowed) or compact_cpus(nopolicy_pool)
    avoid_mask = compact_cpus(avoid_pool) or nopolicy_mask

    def rb(place: str, pool: List[int], threads: int) -> Dict:
        if place == "nopolicy":
            cpus = nopolicy_mask
        elif place == "avoid":
            cpus = avoid_mask
        else:
            cpus = compact_cpus(pool[: max(threads, 1)] or pool)
        return {"cpus": cpus, "threads": int(threads)}

    rows: List[Dict] = []
    for gather in ("torch", "uva"):
        rows.append(
            {
                "name": f"{gather}-base",
                "gather": gather,
                "meta": {"place": "base", "threads": 0, "kind": "base"},
            }
        )
        for place, pool in placements.items():
            if not pool:
                continue
            for threads in _thread_grid(len(pool), quick, dense=sat):
                rows.append(
                    {
                        "name": f"{gather}-{place}-{threads}t",
                        "gather": gather,
                        "rebuild": rb(place, pool, threads),
                        "meta": {"place": place, "threads": threads, "kind": "rebuild"},
                    }
                )

    max_by_place = {place: min(len(pool), 24) for place, pool in placements.items() if pool}
    copy_jobs = [
        ("torch", "nopolicy", "bulk", 12.0),
        ("uva", "nopolicy", "bulk", 12.0),
        ("torch", "isolated", "slotted", max(copy_gbps, 0.5)),
        ("uva", "isolated", "slotted", max(copy_gbps, 0.5)),
        ("torch", "isolated", "bulk", 12.0),
        ("uva", "isolated", "bulk", 12.0),
    ]
    if not quick:
        copy_jobs.extend(
            [
                ("torch", "nopolicy", "slotted", max(copy_gbps, 0.5)),
                ("uva", "nopolicy", "slotted", max(copy_gbps, 0.5)),
                ("torch", None, "bulk", 12.0),
                ("uva", None, "bulk", 12.0),
            ]
        )
    for gather, place, mode, gbps in copy_jobs:
        tag = f"{mode}{int(gbps)}"
        if place is None:
            rows.append(
                {
                    "name": f"{gather}-base-{tag}",
                    "gather": gather,
                    "copy": {"mode": mode, "gbps": gbps, "core": None},
                    "meta": {"place": "base", "threads": 0, "kind": "copy", "copy": tag},
                }
            )
            continue
        pool = placements.get(place) or iso_pool
        threads = max_by_place.get(place) or min(len(pool), 24)
        rows.append(
            {
                "name": f"{gather}-{place}-{threads}t-{tag}",
                "gather": gather,
                "rebuild": rb(place, pool, threads),
                "copy": {"mode": mode, "gbps": gbps, "core": None},
                "meta": {
                    "place": place,
                    "threads": threads,
                    "kind": "copy",
                    "copy": tag,
                },
            }
        )

    membw_places = ("nopolicy", "isolated") if not quick else ("nopolicy",)
    for gather in ("torch", "uva"):
        for place in membw_places:
            pool = placements.get(place)
            if not pool:
                continue
            threads = max_by_place.get(place) or min(len(pool), 24)
            if place == "nopolicy":
                cpus = nopolicy_mask
            elif place == "avoid":
                cpus = avoid_mask
            else:
                cpus = compact_cpus(pool[:threads] or pool)
            rows.append(
                {
                    "name": f"{gather}-{place}-{threads}t-membw",
                    "gather": gather,
                    "membw": {"cpus": cpus, "threads": int(threads)},
                    "meta": {"place": place, "threads": threads, "kind": "membw"},
                }
            )
    if sat:
        rows = [
            r
            for r in rows
            if r["gather"] == "torch"
            and "copy" not in r
            and r["meta"].get("kind") != "membw"
            and (
                r["meta"].get("kind") == "base"
                or (r["meta"].get("kind") == "rebuild" and r["meta"].get("place") == "nopolicy")
            )
        ]
    return rows


def ccd_scenarios(quick: bool = False) -> List[Dict]:
    """Rebuild cores swept per placement relative to the serve CCD (torch gather)."""
    from topology import allowed_cpus, compact_cpus, numa_cpus, parse_cpu_list, physical_first

    local = set(numa_cpus(int(LAYOUT.get("numa", 0))))
    remote = physical_first([c for c in allowed_cpus() if c not in local])
    pools = {
        "serve-cores": parse_cpu_list(SERVE),
        "serve-smt": parse_cpu_list(LAYOUT.get("serve_smt", "")),
        "same-ccd": parse_cpu_list(LAYOUT.get("same_ccd", "")),
        "other-ccd": parse_cpu_list(LAYOUT.get("other_ccd", "")),
        "remote": remote,
    }
    grids = {
        "serve-cores": (1, 2, 4),
        "serve-smt": (1, 2, 4),
        "same-ccd": (1, 2, 3),
        "other-ccd": (2, 4, 8, 16, 24),
        "remote": (4, 8, 16, 24, 32),
    }
    if quick:
        grids = {k: (v[0], v[-1]) for k, v in grids.items()}
    rows: List[Dict] = [{"name": "torch-base", "gather": "torch", "meta": {"place": "base", "threads": 0, "kind": "base"}}]
    for place, pool in pools.items():
        if not pool:
            continue
        pts = sorted({min(t, len(pool)) for t in grids[place]})
        for threads in pts:
            rows.append(
                {
                    "name": f"torch-{place}-{threads}t",
                    "gather": "torch",
                    "rebuild": {"cpus": compact_cpus(pool[:threads]), "threads": int(threads)},
                    "meta": {"place": place, "threads": threads, "kind": "rebuild"},
                }
            )
    for place in ("same-ccd", "other-ccd", "remote"):
        pool = pools[place]
        if not pool:
            continue
        threads = min(len(pool), 24)
        rows.append(
            {
                "name": f"torch-{place}-{threads}t-membw",
                "gather": "torch",
                "membw": {"cpus": compact_cpus(pool[:threads]), "threads": int(threads)},
                "meta": {"place": place, "threads": threads, "kind": "membw"},
            }
        )
    return rows


def util_scenarios(quick: bool = False) -> List[Dict]:
    """Serve-only load sweep: how many host cores one GPU's serve process burns."""
    qps_grid = (50, 200, 0) if quick else (25, 50, 100, 200, 400, 0)
    rows = []
    for gather in ("torch", "uva"):
        for qps in qps_grid:
            rows.append(
                {
                    "name": f"{gather}-util-q{qps}" if qps else f"{gather}-util-closed",
                    "gather": gather,
                    "qps": float(qps),
                    "overlap": False,
                    "meta": {"place": "base", "threads": 0, "kind": "util", "qps": qps},
                }
            )
        rows.append(
            {
                "name": f"{gather}-util-sat",
                "gather": gather,
                "qps": 0.0,
                "overlap": True,
                "meta": {"place": "base", "threads": 0, "kind": "util", "qps": "sat"},
            }
        )
    return rows


def _cpu_ticks() -> Dict[int, tuple]:
    out: Dict[int, tuple] = {}
    try:
        with open("/proc/stat") as handle:
            for line in handle:
                if not line.startswith("cpu") or line.startswith("cpu "):
                    continue
                parts = line.split()
                nums = [int(x) for x in parts[1:]]
                out[int(parts[0][3:])] = (sum(nums), nums[3] + (nums[4] if len(nums) > 4 else 0))
    except OSError:
        pass
    return out


def _busy(before: Dict[int, tuple], after: Dict[int, tuple], cpus: List[int]) -> Dict[str, float]:
    util = {}
    for cpu in cpus:
        if cpu in before and cpu in after:
            dt = after[cpu][0] - before[cpu][0]
            di = after[cpu][1] - before[cpu][1]
            util[str(cpu)] = 1.0 - di / dt if dt > 0 else 0.0
    return util


def copy_scenarios(quick: bool = False) -> List[Dict]:
    """Green H2D vs serve, scaled to 2× EPYC 9684X 8-GPU leftover rebuild.

    One 8-thread CCD worker rebuilds 15.49 users/s at L=1024 (measured on 7513,
    one CCD). 9684X NPS4 gives 2 leftover CCDs per GPU → 16 workers/node
    → 248 users/s node, 31 users/s per home GPU. Each user is a 10 MiB KV blob.
    Sweep is the copy-engine load in users/s on this GPU, covering both the
    sharded leftover (31) and the whole-node leftover landing here (248).
    """
    from config import ModelConfig

    hist_len = 1024
    kv_bytes = int(hist_len * ModelConfig().width * 2)
    # per-GPU users/s. 31 = 2 workers; 248 = 16 workers (node leftover).
    users = (31, 248) if quick else (16, 31, 62, 124, 248, 400)
    rows: List[Dict] = []
    for gather in ("torch", "uva"):
        rows.append(
            {
                "name": f"{gather}-base",
                "gather": gather,
                "meta": {
                    "place": "base",
                    "threads": 0,
                    "kind": "base",
                    "copy": "",
                    "gbps": 0.0,
                    "users_per_s": 0,
                    "kv_bytes": kv_bytes,
                },
            }
        )
        for mode in ("bulk", "slotted"):
            for u in users:
                gbps = float(u) * kv_bytes / 1e9
                tag = f"{mode}-{u}u"
                rows.append(
                    {
                        "name": f"{gather}-{tag}",
                        "gather": gather,
                        "copy": {
                            "mode": mode,
                            "gbps": gbps,
                            "core": COPY_CORE if mode == "bulk" else None,
                        },
                        "meta": {
                            "place": "base",
                            "threads": 0,
                            "kind": "copy",
                            "copy": mode,
                            "gbps": gbps,
                            "users_per_s": int(u),
                            "kv_bytes": kv_bytes,
                        },
                    }
                )
    return rows


def serve_main(args) -> None:
    logical = 0
    if str(args.device).startswith("cuda:") and str(args.device).split(":")[1].isdigit():
        logical = int(str(args.device).split(":")[1])
    from topology import physical_gpu_index

    layout = apply_cpu_layout(physical_gpu_index(logical))
    print("cpu_layout", json.dumps(layout), flush=True)
    if args.gpu_sat:
        args.overlap = True
        if "--qps" not in sys.argv:
            args.qps = 0.0
    if args.suite in ("pressure", "ccd", "util", "copy") and "--kv-swapin-frac" not in sys.argv:
        args.kv_swapin_frac = 0.0
    if args.suite == "main":
        plan = scenarios(args.copy_gbps)
    elif args.suite == "followup":
        plan = followup_scenarios(args.copy_gbps)
    elif args.suite == "ccd":
        plan = ccd_scenarios(quick=bool(args.quick))
    elif args.suite == "util":
        plan = util_scenarios(quick=bool(args.quick))
    elif args.suite == "copy":
        plan = copy_scenarios(quick=bool(args.quick))
    else:
        plan = pressure_scenarios(args.copy_gbps, quick=bool(args.quick), sat=bool(args.gpu_sat))
    if "--serve-cpus" not in sys.argv:
        args.serve_cpus = SERVE
    serve_cpus = parse_cpus(args.serve_cpus)
    if serve_cpus:
        args.serve_threads = min(int(args.serve_threads), len(serve_cpus))
    os.sched_setaffinity(0, set(serve_cpus))
    os.environ["OMP_NUM_THREADS"] = str(args.serve_threads)
    os.environ["OMP_PROC_BIND"] = "close"
    os.environ["OMP_PLACES"] = "cores"
    os.environ["OMP_WAIT_POLICY"] = "passive"
    os.environ["GOMP_CPU_AFFINITY"] = " ".join(str(c) for c in serve_cpus)
    import torch

    torch.set_num_threads(args.serve_threads)
    if not torch.cuda.is_available():
        print("no cuda")
        return
    global host_copy
    from cpu_kernels import host_copy as _host_copy
    from config import ModelConfig

    host_copy = _host_copy

    width = ModelConfig().width
    server = Server(args, torch)
    ring = f"/dev/shm/cdu_ring_{os.getpid()}"
    ring_t = torch.from_file(ring, shared=True, size=args.ring_slots * args.hist_len * width, dtype=torch.bfloat16)
    ring_t.fill_(0.0)
    try:
        host_register(ring_t)
    except RuntimeError as exc:
        print(f"[serve] ring host_register failed ({exc}); pageable H2D", flush=True)
    ring_t = ring_t.view(args.ring_slots, args.hist_len, width)
    common = {
        "hist_len": args.hist_len,
        "rebuild_rows": args.rebuild_rows,
        "ring": ring,
        "ring_slots": args.ring_slots,
    }
    print(
        f"[serve] suite={args.suite} scenarios={len(plan)} kv_swapin={args.kv_swapin_frac} "
        f"plan_before_pin names={[s['name'] for s in plan[:8]]}",
        flush=True,
    )
    if args.only:
        keep = set(args.only.split(","))
        plan = [s for s in plan if s["name"] in keep]
    if not args.uva:
        plan = [s for s in plan if s["gather"] != "uva"]
    order = []
    for rep in range(args.repeats):
        seq = list(plan)
        if rep % 2 == 1:
            seq.reverse()
        order.extend((rep, s) for s in seq)

    results: Dict[str, List[Dict]] = {s["name"]: [] for s in plan}
    server.harvest(1.0, args.qps, None, "torch")
    server.harvest(1.0, args.qps, None, "nt")
    for rep, sc in order:
        handles = []
        tag = f"{os.getpid()}_{sc['name']}_{rep}"
        if sc.get("rebuild") and sc["rebuild"].get("cpus"):
            handles.append(spawn_worker("rebuild", sc["rebuild"], common, tag + "_rb"))
        if sc.get("membw") and sc["membw"].get("cpus"):
            handles.append(spawn_worker("membw", sc["membw"], common, tag + "_bw"))
        copier = None
        if sc.get("copy"):
            c = sc["copy"]
            copier = GreenCopier(
                torch, ring_t, server.device, c["mode"], c["gbps"], 64, args.slot_pages, c.get("core")
            )
            copier.start()
        time.sleep(0.5)
        overlap0 = getattr(args, "overlap", False)
        if "overlap" in sc:
            args.overlap = bool(sc["overlap"])
        ticks0, times0, wall0 = _cpu_ticks(), os.times(), time.perf_counter()
        row = server.harvest(args.seconds, sc.get("qps", args.qps), copier, sc["gather"])
        ticks1, times1, wall1 = _cpu_ticks(), os.times(), time.perf_counter()
        args.overlap = overlap0
        cpu_s = (times1.user - times0.user) + (times1.system - times0.system)
        row["serve_cores_used"] = cpu_s / max(wall1 - wall0, 1e-9)
        row["serve_core_util"] = _busy(ticks0, ticks1, serve_cpus + [COPY_CORE])
        row["rep"] = rep
        if copier is not None:
            row["copy"] = copier.stop()
        row["workers"] = [stop_worker(h) for h in handles]
        results[sc["name"]].append(row)
        print(
            f"[{sc['name']:>18s} r{rep}] e2e p50 {row['e2e_p50']:.3f} p99 {row['e2e_p99']:.3f} | "
            f"gather {row['cpu_gather_p50']:.3f}/{row['cpu_gather_p99']:.3f} "
            f"xfer {row['xfer_p50']:.3f}/{row['xfer_p99']:.3f} gpu {row['gpu_p50']:.3f}/{row['gpu_p99']:.3f} "
            f"host {row['host_other_p50']:.3f}/{row['host_other_p99']:.3f} "
            f"qps {row.get('achieved_qps', 0):.1f} gpu% {row.get('gpu_util_p50', 0):.0f} "
            f"{row.get('copy', '')} {row['workers']}",
            flush=True,
        )
        torch.cuda.synchronize()
        time.sleep(0.5)

    payload = {
        "schema": "cpu-dense-update-interference-v2",
        "host": os.uname().nodename,
        "device": torch.cuda.get_device_name(server.device),
        "layout": layout,
        "args": vars(args),
        "scenarios": plan,
        "results": results,
    }
    out = args.out
    if args.archive_dir:
        os.makedirs(args.archive_dir, exist_ok=True)
        out = os.path.join(args.archive_dir, os.path.basename(args.out))
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print("wrote", out, flush=True)
    if args.archive_dir and os.path.abspath(out) != os.path.abspath(args.out):
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
    os.remove(ring)
    os._exit(0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", default="serve", choices=["serve", "rebuild", "membw"])
    # serve
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--serve-cpus", default=SERVE)
    p.add_argument("--serve-threads", type=int, default=4)
    p.add_argument("--table-rows", type=int, default=8 << 20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--cands", type=int, default=512)
    p.add_argument("--kv-len", type=int, default=2048)
    p.add_argument("--host-kv-users", type=int, default=0)
    p.add_argument("--kv-swapin-frac", type=float, default=0.15, help="fraction of iters that H2D a host KV page")
    p.add_argument("--qps", type=float, default=200.0, help="serve iterations per second")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--copy-gbps", type=float, default=2.0)
    p.add_argument("--slot-pages", type=int, default=8)
    p.add_argument("--uva", action="store_true")
    p.add_argument("--only", default="")
    p.add_argument("--suite", default="main", choices=["main", "followup", "pressure", "ccd", "util", "copy"])
    p.add_argument("--quick", action="store_true", help="fewer thread / copy points for a smoke run")
    p.add_argument(
        "--overlap",
        action="store_true",
        help="pipeline gather/H2D of request i with GPU of request i-1 (copy stream)",
    )
    p.add_argument(
        "--gpu-sat",
        action="store_true",
        help="GPU-saturated pressure: overlap + flood + max-thread torch rows only",
    )
    p.add_argument("--out", default=os.path.join(HERE, "interference_bench.json"))
    p.add_argument("--archive-dir", default="")
    # shared
    p.add_argument("--hist-len", type=int, default=1024)
    p.add_argument("--rebuild-rows", type=int, default=2 << 20)
    p.add_argument("--ring-slots", type=int, default=8)
    # worker
    p.add_argument("--cpus", default="")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--sched", default="normal", choices=["normal", "idle", "nice"])
    p.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--pack", default="plain", choices=["plain", "nt"])
    p.add_argument("--ring", default="")
    p.add_argument("--ready", default="")
    p.add_argument("--stats", default="")
    args = p.parse_args()
    if args.role == "serve":
        serve_main(args)
    else:
        worker_main(args)


if __name__ == "__main__":
    main()
