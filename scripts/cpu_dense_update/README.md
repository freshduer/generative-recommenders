# CPU Green-KV 更新（不影响 GPU inference）

Dense `θ_{e+1}` 发布后，旧 KV 与新权重不兼容。Green KV 整段重算在 **host CPU** 上完成；GPU 只做 inference。提交用 **paged KV + iteration-boundary flip**，serve stream 从不 `wait` copy stream。

## 设计

```
请求 ──► GPU serve stream (CUDA graph append)
              │
              ├─ ready_epoch[u] == e+1  →  Green append（缺的 token 走 catch-up）
              ├─ Blue 仍在              →  Blue SWR（不阻塞）
              └─ Blue 已退役            →  请求路径上的 GPU prefill（miss）

CPU workers ──► Queue A GPU-resident ──► fused HSTU prefill ──► pinned ring
            └─ Queue B host-tier     ──► 直接覆盖 host DRAM

Copy-only stream ──► 分块 H2D → 新 Green pages ──► Event.query()
                                                      │
                              serve iteration 边界 ──► block-table flip
```

隔离不变量：

1. Serve stream **不**发 Green prefill。
2. Serve stream **不** `cudaStreamWaitEvent` / `synchronize` copy stream。
3. H2D 只写新分配的 Green pages；live 指针在 iteration 边界才翻转。
4. 拷贝未完成的用户继续走 Blue，**绝不**在关键路径等 CPU。
5. PCIe 按 switch 限速，避免挡住 serving 自己的 H2D。
6. CPU worker 只用 serve 剩下的物理核，不进 serve 的 LLC/CCD 和 SMT 兄弟核；独立进程 + 独立 cpuset。
7. ring 满时对 CPU worker 反压，不丢已经算完的高价值 job。

## 先更新高价值用户

```
value(u) = E[requests before Blue retire] × dQ(u)
cost(u)  = measured_cpu_ms(L_u)
score(u) = value(u) / cost(u)
```

Queue A = 当前 GPU 常驻用户（占 HBM，近期会回来）。Queue B = host 层。copy ring 反压时 worker 改算 Queue B，CPU 不闲。

## CPU kernel

| 算子 | 做法 |
|---|---|
| LayerNorm / UVQK / Output GEMM | `torch.addmm` → oneDNN/MKL，bf16 可选 |
| Causal HSTU attention | 融合 flash 式：K-tile、AVX-512 SiLU、窗口/context 块跳过 |
| 最后一层 | 只算 K/V 投影 |
| 写出 | 直接写入 `[T, layers, 2, H, D]` 的 pinned ring |

本机 Xeon 6438Y+ 支持 AMX，但内核 5.4 看不到 `amx_tile`。可用 AVX512-BF16 / VNNI。线上 5.16+ 内核会自动更高。

## 运行

```bash
cd scripts/cpu_dense_update
python test_kernels.py
python test_parity.py
python bench_kernels.py --quick
python bench_isolation.py --seconds 2
python bench_interference.py --uva          # 多进程干扰 breakdown，见 INTERFERENCE.md
python sim.py
python run_demo.py
```

作图：

```bash
python results/paper_figures/dense-method/build_appendix.py
python results/paper_figures/dense-method/plot_all.py
```
