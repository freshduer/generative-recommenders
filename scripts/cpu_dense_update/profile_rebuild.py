#!/usr/bin/env python3
"""Per-user cost breakdown of one CPU Green-KV rebuild.

Stages: history gather -> per layer (LN, UVQK GEMM, attention, output) ->
last-layer K/V projection -> pack to bf16 -> write into the pinned ring.
Also reports FLOPs and bytes so each stage can be placed on a roofline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cpus", default="8-31")
    p.add_argument("--threads", default="8,24")
    p.add_argument("--lengths", default="512,1024,2048")
    p.add_argument("--dtypes", default="fp32,bf16")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out", default=os.path.join(HERE, "rebuild_profile.json"))
    args = p.parse_args()
    from topology import allowed_cpus, parse_cpu_list, rebuild_layout, physical_gpu_index

    cpus = parse_cpu_list(args.cpus)
    allowed = set(allowed_cpus())
    cpus = [c for c in cpus if c in allowed] if allowed else cpus
    if not cpus:
        lay = rebuild_layout(physical_gpu_index(0), n_serve=4)
        cpus = parse_cpu_list(lay["disjoint"]["cpus"] or lay["other_ccd"] or lay["serve"])
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    import torch
    import torch.nn.functional as F

    from config import ModelConfig
    from cpu_kernels import host_copy
    from cpu_kernels.attention_tiled import tiled_hstu_attn
    from cpu_kernels.pack import pack_kv_blob
    from cpu_kernels.prefill import CpuHstuStack

    cfg = ModelConfig()
    D, H, hd = cfg.embedding_dim, cfg.heads, cfg.head_dim
    W = H * hd
    rows = 2 << 20
    table = torch.empty(rows, D, dtype=torch.bfloat16)
    table.fill_(0.01)
    results = []

    for threads in [int(t) for t in args.threads.split(",")]:
        torch.set_num_threads(threads)
        for dname in args.dtypes.split(","):
            dtype = torch.bfloat16 if dname == "bf16" else torch.float32
            stack = CpuHstuStack.random(cfg, seed=2, compute_dtype=dtype)
            for L in [int(v) for v in args.lengths.split(",")]:
                ring = torch.empty(L, cfg.width, dtype=torch.bfloat16).pin_memory()
                offsets = torch.tensor([0, L], dtype=torch.int64)
                acc = {}

                def tick(name, t0):
                    acc[name] = acc.get(name, 0.0) + (time.perf_counter() - t0) * 1e3
                    return time.perf_counter()

                for it in range(args.iters + 1):
                    if it == 1:
                        acc.clear()
                    t = time.perf_counter()
                    ids = (torch.rand(L) ** 3 * rows).long()
                    x = torch.index_select(table, 0, ids).float().to(dtype)
                    t = tick("gather", t)
                    keys, values = [], []
                    for li, layer in enumerate(stack.layers):
                        normed = F.layer_norm(x.float(), (D,), layer.in_norm_w.float(), layer.in_norm_b.float(), 1e-6).to(dtype)
                        t = tick("layernorm", t)
                        if li == len(stack.layers) - 1:
                            v = torch.addmm(layer.uvqk_bias[W : 2 * W], normed, layer.uvqk_weight[:, W : 2 * W])
                            k = torch.addmm(layer.uvqk_bias[3 * W :], normed, layer.uvqk_weight[:, 3 * W :])
                            keys.append(k.view(-1, H, hd).float())
                            values.append(v.view(-1, H, hd).float())
                            t = tick("last_kv_gemm", t)
                            break
                        uvqk = torch.addmm(layer.uvqk_bias, normed, layer.uvqk_weight)
                        t = tick("uvqk_gemm", t)
                        u, v, q, k = torch.split(uvqk, [W, W, W, W], dim=1)
                        u = F.silu(u.float())
                        q = q.reshape(-1, H, hd).float()
                        k = k.reshape(-1, H, hd).float()
                        v = v.reshape(-1, H, hd).float()
                        keys.append(k)
                        values.append(v)
                        attn = tiled_hstu_attn(q, k, v, offsets, layer.alpha, L)
                        t = tick("attention", t)
                        a = attn.reshape(L, W)
                        gated = u * F.layer_norm(a, (W,), layer.out_norm_w.float(), layer.out_norm_b.float(), 1e-6)
                        y = torch.cat([u, a, gated], dim=1).to(dtype)
                        t = tick("out_elementwise", t)
                        x = torch.addmm(x, y, layer.out_weight)
                        t = tick("out_gemm", t)
                    blob = pack_kv_blob(keys, values, dtype=torch.bfloat16)
                    t = tick("pack_bf16", t)
                    ring.copy_(blob.view(L, -1))
                    t = tick("ring_write_plain", t)
                    host_copy.copy(ring, blob.view(L, -1), True, threads)
                    t = tick("ring_write_nt", t)
                for key in acc:
                    acc[key] /= args.iters
                n_full = cfg.layers - 1
                flops = {
                    "uvqk_gemm": n_full * 2 * L * D * 4 * W,
                    "out_gemm": n_full * 2 * L * 3 * W * D,
                    "attention": n_full * 2 * 2 * (L * L / 2) * W,
                    "last_kv_gemm": 2 * L * D * 2 * W,
                }
                total = sum(v for k, v in acc.items() if k != "ring_write_nt")
                row = {
                    "threads": threads,
                    "dtype": dname,
                    "length": L,
                    "stage_ms": acc,
                    "total_ms": total,
                    "gflops": {k: v / 1e9 for k, v in flops.items()},
                    "achieved_gflops": {k: flops[k] / (acc[k] * 1e6) for k in flops if acc.get(k)},
                    "kv_mbytes": L * cfg.width * 2 / 2**20,
                    "gather_mbytes": L * D * 2 / 2**20,
                    "users_per_s": 1e3 / total,
                    "kv_gbps_out": L * cfg.width * 2 / (total / 1e3) / 1e9,
                }
                results.append(row)
                print(
                    f"T={threads:>2} {dname} L={L:>4}: total {total:7.1f} ms | "
                    + " ".join(f"{k} {v:.1f}" for k, v in acc.items()),
                    flush=True,
                )
    with open(args.out, "w") as fh:
        json.dump({"schema": "cpu-dense-rebuild-profile-v1", "cpus": args.cpus, "rows": results}, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
