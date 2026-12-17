#!/usr/bin/env python3
"""CPU-only HSTU operator ablations. Same math, W=0 (full causal).

Compares pack / AVX SiLU / interior mask-free / last-layer KV-only.
Window skip is not in this table — the GPU kernel already does that.
"""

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
    cpp_backend,
    score_op,
    tiled_hstu_attn_dense,
)
from cpu_kernels.prefill import CpuHstuLayer, CpuHstuStack, set_cpu_threads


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


def bench_score(repeats: int) -> Dict:
    ext = cpp_backend()
    if ext is None:
        raise SystemExit("cpp kernel failed to load")
    rows, cols = 64, 64
    inv = 1.0 / 4096.0
    loops = 4000
    out = {}
    for name, op in (("silu_avx", "silu"), ("silu_scalar", "silu_scalar"), ("softmax", "softmax")):
        buf = torch.randn(rows, cols)

        def run(buf=buf, op=op) -> None:
            score_op(buf, inv, op, loops)

        out[name] = median_ms(run, 8, repeats) / loops
    out["silu_vs_softmax"] = out["softmax"] / max(out["silu_avx"], 1e-9)
    out["scalar_vs_avx"] = out["silu_scalar"] / max(out["silu_avx"], 1e-9)
    print(
        f"score 64x64  silu_avx={out['silu_avx']:.4f}  "
        f"silu_scalar={out['silu_scalar']:.4f}  softmax={out['softmax']:.4f}  "
        f"softmax/silu={out['silu_vs_softmax']:.2f}x",
        flush=True,
    )
    return out


def bench_attn(lengths: List[int], threads: int) -> List[Dict]:
    variants = ("ours", "nopack", "scalar", "maskall")
    alpha = 1.0 / (128 ** 0.5)
    rows = []
    for length in lengths:
        q = torch.randn(1, 4, length, 128)
        k = torch.randn(1, 4, length, 128)
        v = torch.randn(1, 4, length, 128)
        lens = torch.tensor([length], dtype=torch.int64)
        warmup = 2 if length <= 1024 else 1
        repeats = 5 if length <= 1024 else 3
        ref = tiled_hstu_attn_dense(
            q, k, v, lens, alpha, length, prefer="auto", schedule="ours"
        )
        row: Dict = {"length": length, "window": 0, "heads": 4, "dim": 128, "threads": threads}
        for name in variants:
            got = tiled_hstu_attn_dense(
                q, k, v, lens, alpha, length, prefer="auto", schedule=name
            )
            err = (ref - got).abs().max().item()
            ms = median_ms(
                lambda n=name: tiled_hstu_attn_dense(
                    q, k, v, lens, alpha, length, prefer="auto", schedule=n
                ),
                warmup,
                repeats,
            )
            row[f"{name}_ms"] = ms
            row[f"{name}_err"] = err
        base = row["ours_ms"]
        for name in variants:
            row[f"{name}_vs_ours"] = row[f"{name}_ms"] / max(base, 1e-9)
        print(
            f"L={length:5d}  ours={row['ours_ms']:.2f}  nopack={row['nopack_ms']:.2f}  "
            f"scalar={row['scalar_ms']:.2f}  maskall={row['maskall_ms']:.2f}  "
            f"err<= {max(row[n + '_err'] for n in variants):.2e}",
            flush=True,
        )
        rows.append(row)
    return rows


def bench_profile(length: int) -> Dict:
    ext = cpp_backend()
    assert ext is not None
    alpha = 1.0 / (128 ** 0.5)
    q = torch.randn(1, 4, length, 128)
    k = torch.randn(1, 4, length, 128)
    v = torch.randn(1, 4, length, 128)
    lens = torch.tensor([length], dtype=torch.int64)
    tiled_hstu_attn_dense(q, k, v, lens, alpha, length, prefer="auto", schedule="ours")
    ext.reset_stats(True)
    tiled_hstu_attn_dense(q, k, v, lens, alpha, length, prefer="auto", schedule="ours")
    stats = ext.read_stats()
    ext.reset_stats(False)
    parts = {
        "pack_ms": stats["ns_pack"] / 1e6,
        "qk_ms": stats["ns_qk"] / 1e6,
        "silu_ms": stats["ns_silu"] / 1e6,
        "av_ms": stats["ns_av"] / 1e6,
    }
    parts["total_ms"] = sum(parts.values())
    print(
        f"profile L={length}  pack={parts['pack_ms']:.2f}  qk={parts['qk_ms']:.2f}  "
        f"silu={parts['silu_ms']:.2f}  av={parts['av_ms']:.2f}",
        flush=True,
    )
    return {"length": length, **parts, **{k: stats[k] for k in ("keep",)}}


def bench_prefill(length: int, threads: int) -> Dict:
    cfg = ModelConfig(layers=5, heads=4, head_dim=128, embedding_dim=512, max_len=length)
    stack = CpuHstuStack.random(cfg, seed=3)
    x = torch.randn(length, cfg.embedding_dim)
    prefer = "auto"
    full = median_ms(lambda: stack.prefill(x, [length], prefer=prefer, last_layer_kv_only=False), 1, 3)
    kv = median_ms(lambda: stack.prefill(x, [length], prefer=prefer, last_layer_kv_only=True), 1, 3)
    layer = stack.layers[0]
    parts = _layer_parts(layer, x, length, prefer)
    last = _last_kv_ms(stack.layers[-1], x)
    print(
        f"prefill L={length} layers=5  full={full:.2f}  last_kv={kv:.2f}  "
        f"save={full / max(kv, 1e-9):.2f}x  "
        f"ln={parts['ln_ms']:.2f} uvqk={parts['uvqk_ms']:.2f} "
        f"attn={parts['attn_ms']:.2f} out={parts['out_ms']:.2f} lastk={last:.2f}",
        flush=True,
    )
    return {
        "length": length,
        "layers": 5,
        "threads": threads,
        "full_ms": full,
        "last_kv_only_ms": kv,
        "speedup": full / max(kv, 1e-9),
        "one_layer": parts,
        "last_layer_kv_ms": last,
    }


def _layer_parts(layer: CpuHstuLayer, x: torch.Tensor, length: int, prefer: str) -> Dict:
    from cpu_kernels.attention_tiled import tiled_hstu_attn

    offsets = torch.tensor([0, length], dtype=torch.int64)
    compute = x.dtype

    def ln() -> torch.Tensor:
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            layer.in_norm_w.float(),
            layer.in_norm_b.float(),
            1e-6,
        ).to(dtype=compute)

    normed = ln()
    heads = layer.num_heads
    hid = layer.hidden_dim
    attn_dim = layer.attn_dim

    def uvqk() -> torch.Tensor:
        return torch.addmm(layer.uvqk_bias, normed, layer.uvqk_weight)

    uv = uvqk()
    split = [hid * heads, hid * heads, attn_dim * heads, attn_dim * heads]
    u, v, q, k = torch.split(uv, split, dim=1)
    qh = q.view(-1, heads, attn_dim).float()
    kh = k.view(-1, heads, attn_dim).float()
    vh = v.view(-1, heads, hid).float()

    def attn() -> torch.Tensor:
        return tiled_hstu_attn(qh, kh, vh, offsets, layer.alpha, length, prefer=prefer)

    at = attn()
    attn_flat = at.reshape(x.shape[0], heads * hid)
    u = F.silu(u.float()).to(dtype=compute)

    def outp() -> torch.Tensor:
        gated = u.float() * F.layer_norm(
            attn_flat,
            (attn_flat.shape[-1],),
            layer.out_norm_w.float(),
            layer.out_norm_b.float(),
            1e-6,
        )
        y = torch.cat([u.float(), attn_flat, gated], dim=1).to(dtype=compute)
        return torch.addmm(x, y, layer.out_weight)

    return {
        "ln_ms": median_ms(lambda: ln(), 2, 7),
        "uvqk_ms": median_ms(lambda: uvqk(), 2, 7),
        "attn_ms": median_ms(lambda: attn(), 2, 5),
        "out_ms": median_ms(lambda: outp(), 2, 7),
    }


def _last_kv_ms(layer: CpuHstuLayer, x: torch.Tensor) -> float:
    compute = x.dtype
    normed = F.layer_norm(
        x.float(), (x.shape[-1],), layer.in_norm_w.float(), layer.in_norm_b.float(), 1e-6
    ).to(dtype=compute)
    width = layer.hidden_dim * layer.num_heads
    w = layer.uvqk_weight
    b = layer.uvqk_bias

    def run() -> None:
        torch.addmm(b[width : 2 * width], normed, w[:, width : 2 * width])
        torch.addmm(b[3 * width : 4 * width], normed, w[:, 3 * width : 4 * width])

    return median_ms(run, 2, 7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default=os.path.join(HERE, "hstu_cpu_ops_bench.json"))
    args = parser.parse_args()
    set_cpu_threads(args.threads)
    name = backend_name()
    print("backend", name, "threads", args.threads, flush=True)
    if not name.startswith("cpp-tiled"):
        raise SystemExit("cpp kernel failed: " + name)
    payload = {
        "schema": "hstu-cpu-ops-v1",
        "backend": name,
        "note": (
            "CPU-unique HSTU operator pieces at W=0. "
            "ours = pack + AVX SiLU + interior. "
            "Window skip is not claimed."
        ),
        "score": bench_score(40),
        "attention": bench_attn([1024, 2048, 4096], args.threads),
        "profile": bench_profile(4096),
        "prefill": bench_prefill(2048, args.threads),
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
