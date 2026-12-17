#!/usr/bin/env python3
"""Per-iteration latency: serve inference vs an L3 attacker on the same LLC.

The timed path is the normal GPU serve request (CPU gather + H2D + HSTU
ranker). Rebuild-like work runs on leftover cores of the same L3; it never
shares physical cores or SMT with serve.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from typing import Callable, List

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in __import__("sys").path:
    __import__("sys").path.insert(0, HERE)

from config import ModelConfig  # noqa: E402
from topology import llc_groups, physical_first, smt_sibling  # noqa: E402


def pin(cpus: List[int]) -> None:
    os.sched_setaffinity(0, {int(c) for c in cpus})


def layout() -> dict:
    groups = llc_groups()
    phys = [physical_first(g) for g in groups]
    serve = phys[0][:4]
    serve_set = set(serve)
    for c in list(serve):
        sib = smt_sibling(c)
        if sib is not None:
            serve_set.add(sib)
    same = [c for c in phys[0] if c not in serve_set][:8]
    other = phys[1][:8] if len(phys) > 1 else []
    l3_kb = 0
    try:
        l3_kb = int(open("/sys/devices/system/cpu/cpu0/cache/index3/size").read().strip().replace("K", ""))
    except OSError:
        l3_kb = 32 * 1024
    return {
        "llc_groups": [str(g[:8]) + ("…" if len(g) > 8 else "") for g in groups],
        "n_llc": len(groups),
        "serve": serve,
        "same_llc": same,
        "other_llc": other,
        "l3_mb": l3_kb / 1024.0,
        "host": os.uname().nodename.split(".")[0],
    }


def stream_attacker(cpus: List[int], stop, ready, mb: float) -> None:
    pin(cpus)
    os.environ["OMP_NUM_THREADS"] = str(max(len(cpus), 1))
    torch.set_num_threads(max(len(cpus), 1))
    n = max(int(mb * (1 << 20) / 4), 1 << 20)
    src = torch.ones(n, dtype=torch.float32)
    dst = torch.empty_like(src)
    dst.copy_(src)
    ready.set()
    while not stop.is_set():
        dst.copy_(src)
        src.add_(0.0)


def hstu_attacker(cpus: List[int], stop, ready, length: int) -> None:
    pin(cpus)
    n_th = max(len(cpus), 1)
    os.environ["OMP_NUM_THREADS"] = str(n_th)
    os.environ["MKL_NUM_THREADS"] = str(n_th)
    torch.set_num_threads(n_th)
    from cpu_kernels.prefill import CpuHstuStack

    stack = CpuHstuStack.random(ModelConfig(), seed=3)
    x = torch.randn(length, stack.layers[0].in_norm_w.numel())
    stack.prefill(x, [length], last_layer_kv_only=True)
    ready.set()
    while not stop.is_set():
        stack.prefill(x, [length], last_layer_kv_only=True)


class ServeRanker:
    def __init__(self, cfg: ModelConfig, batch: int, m_tokens: int, kv_len: int, device) -> None:
        import torch.nn.functional as F

        self.F = F
        d, h, hd = cfg.embedding_dim, cfg.heads, cfg.head_dim
        major = torch.cuda.get_device_capability(device)[0]
        dt = torch.bfloat16 if major >= 8 else torch.float16
        self.cfg, self.B, self.M, self.dt = cfg, batch, m_tokens, dt
        self.w_uvqk = [torch.randn(d, 4 * h * hd, device=device, dtype=dt) * 0.02 for _ in range(cfg.layers)]
        self.w_out = [torch.randn(h * hd, d, device=device, dtype=dt) * 0.02 for _ in range(cfg.layers)]
        self.k = [torch.randn(batch, h, kv_len, hd, device=device, dtype=dt) for _ in range(cfg.layers)]
        self.v = [torch.randn(batch, h, kv_len, hd, device=device, dtype=dt) for _ in range(cfg.layers)]
        self.x = torch.zeros(batch * m_tokens, d, device=device, dtype=dt)
        self.score = torch.zeros(batch * m_tokens, device=device, dtype=dt)

    def forward(self) -> None:
        F = self.F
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


class ServeCtx:
    def __init__(
        self,
        serve: List[int],
        rows: int,
        users: int,
        new_tokens: int,
        cands: int,
        kv_len: int,
    ) -> None:
        pin(serve)
        os.environ["OMP_NUM_THREADS"] = str(len(serve))
        torch.set_num_threads(len(serve))
        cfg = ModelConfig()
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        self.rows = rows
        self.B, self.M = users, new_tokens + cands
        n_tok = self.B * self.M
        print(f"[serve] ranker B={self.B} M={self.M} kv={kv_len}", flush=True)
        self.ranker = ServeRanker(cfg, self.B, self.M, kv_len, device)
        print(f"[serve] host table {rows} x {cfg.embedding_dim} {self.ranker.dt}", flush=True)
        self.table = torch.empty(rows, cfg.embedding_dim, dtype=self.ranker.dt)
        self.stage = torch.empty(n_tok, cfg.embedding_dim, dtype=self.ranker.dt).pin_memory()
        self.ids = torch.empty(n_tok, dtype=torch.int64)
        self.stream = torch.cuda.Stream(device=device, priority=-1)
        print("[serve] warmup + CUDA graph", flush=True)
        for _ in range(8):
            torch.randint(0, rows, (n_tok,), out=self.ids)
            torch.index_select(self.table, 0, self.ids, out=self.stage)
            with torch.cuda.stream(self.stream):
                self.ranker.x.copy_(self.stage, non_blocking=True)
                self.ranker.forward()
            self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.ranker.forward()
        print("[serve] ready", flush=True)

    def run(self, n_iter: int) -> np.ndarray:
        ms = np.empty(n_iter, dtype=np.float64)
        n_tok = self.B * self.M
        for i in range(n_iter):
            torch.randint(0, self.rows, (n_tok,), out=self.ids)
            t0 = time.perf_counter()
            torch.index_select(self.table, 0, self.ids, out=self.stage)
            with torch.cuda.stream(self.stream):
                self.ranker.x.copy_(self.stage, non_blocking=True)
                self.graph.replay()
            self.stream.synchronize()
            ms[i] = (time.perf_counter() - t0) * 1e3
        return ms


def gather_loop(serve: List[int], n_iter: int, rows: int, dim: int, batch: int) -> np.ndarray:
    pin(serve)
    os.environ["OMP_NUM_THREADS"] = str(len(serve))
    torch.set_num_threads(len(serve))
    table = torch.randn(rows, dim)
    out = torch.empty(batch, dim)
    ids = torch.empty(batch, dtype=torch.int64)
    ms = np.empty(n_iter, dtype=np.float64)
    for _ in range(min(32, n_iter)):
        torch.randint(0, rows, (batch,), out=ids)
        torch.index_select(table, 0, ids, out=out)
    for i in range(n_iter):
        torch.randint(0, rows, (batch,), out=ids)
        t0 = time.perf_counter()
        torch.index_select(table, 0, ids, out=out)
        ms[i] = (time.perf_counter() - t0) * 1e3
    return ms


def run_one(
    serve: List[int],
    attack: List[int],
    l3_mb: float,
    work: Callable[[], np.ndarray],
    attack_kind: str,
    length: int,
) -> np.ndarray:
    ctx = get_context("spawn")
    stop = ctx.Event()
    ready = ctx.Event()
    proc = None
    if attack:
        if attack_kind == "hstu":
            proc = ctx.Process(target=hstu_attacker, args=(attack, stop, ready, length))
        else:
            proc = ctx.Process(target=stream_attacker, args=(attack, stop, ready, max(l3_mb * 2.5, 64.0)))
        proc.start()
        print(f"[attack] started pid={proc.pid} kind={attack_kind}", flush=True)
        if not ready.wait(timeout=90):
            raise RuntimeError(f"attacker {attack_kind} not ready")
        print("[attack] ready", flush=True)
    try:
        return work()
    finally:
        if proc is not None:
            stop.set()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("serve", "gather", "cpu_hstu"), default="serve")
    p.add_argument("--attack", choices=("stream", "hstu"), default="hstu")
    p.add_argument("--iters", type=int, default=0)
    p.add_argument("--rows", type=int, default=1 << 20)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--batch", type=int, default=4352)
    p.add_argument("--users", type=int, default=8)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--cands", type=int, default=512)
    p.add_argument("--kv-len", type=int, default=2048)
    p.add_argument("--length", type=int, default=256, help="rebuild HSTU length")
    p.add_argument("--only", default="", help="comma names: none,same_llc,other_llc")
    p.add_argument("--out", default=os.path.join(HERE, "data", "l3_trace.npz"))
    args = p.parse_args()
    if args.iters <= 0:
        args.iters = {"serve": 2500, "gather": 4000, "cpu_hstu": 500}[args.mode]
    loc = layout()
    loc.update(
        {
            "mode": args.mode,
            "attack": args.attack,
            "length": args.length,
            "rows": args.rows,
            "dim": args.dim,
            "batch": args.batch,
            "users": args.users,
            "new_tokens": args.new_tokens,
            "cands": args.cands,
            "kv_len": args.kv_len,
        }
    )
    print(json.dumps({k: loc[k] for k in loc if k != "llc_groups"}, indent=2), flush=True)
    print("llc", loc["llc_groups"], flush=True)
    cases = [("none", []), ("same_llc", loc["same_llc"])]
    if loc["other_llc"]:
        cases.append(("other_llc", loc["other_llc"]))
    want = {x.strip() for x in args.only.split(",") if x.strip()}
    if want:
        cases = [(n, a) for n, a in cases if n in want]

    serve_ctx = None
    if args.mode == "serve":
        serve_ctx = ServeCtx(
            loc["serve"], args.rows, args.users, args.new_tokens, args.cands, args.kv_len
        )

    def work() -> np.ndarray:
        if serve_ctx is not None:
            return serve_ctx.run(args.iters)
        if args.mode == "cpu_hstu":
            from cpu_kernels.prefill import CpuHstuStack

            pin(loc["serve"])
            os.environ["OMP_NUM_THREADS"] = str(len(loc["serve"]))
            torch.set_num_threads(len(loc["serve"]))
            stack = CpuHstuStack.random(ModelConfig(), seed=2)
            x = torch.randn(args.length, stack.layers[0].in_norm_w.numel())
            for _ in range(min(4, args.iters)):
                stack.prefill(x, [args.length], last_layer_kv_only=True)
            ms = np.empty(args.iters, dtype=np.float64)
            for i in range(args.iters):
                t0 = time.perf_counter()
                stack.prefill(x, [args.length], last_layer_kv_only=True)
                ms[i] = (time.perf_counter() - t0) * 1e3
            return ms
        return gather_loop(loc["serve"], args.iters, args.rows, args.dim, args.batch)

    traces = {}
    for name, attack in cases:
        if name != "none" and not attack:
            print("skip", name, "no cores", flush=True)
            continue
        print(f"run {name} mode={args.mode} attack={args.attack} cpus={attack}", flush=True)
        traces[name] = run_one(
            loc["serve"], attack, loc["l3_mb"], work, args.attack, args.length
        )
        t = traces[name]
        print(
            f"  n={t.size} p50={np.median(t):.3f} p99={np.percentile(t, 99):.3f} "
            f"max={t.max():.3f} ms",
            flush=True,
        )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, **traces, meta=json.dumps(loc))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
