# CPU 重算 Green KV 对 GPU 推理的干扰：breakdown 与缓解

论文图在 `results/paper_figures/dense-method/`（M1 / M2 / C1 / C2）。本文件是测量备忘。

按节点归档：`data/<host>_<cpu>/`。gpu13 限频结果在 `data/gpu13_xeon_throttled_*`。
论文只引用 `probe_*.json` 里 `healthy=true` 的绝对值。

`apply_cpu_layout` 按 L3/CCD 分组：serve 占一个 LLC，rebuild 不进该组及其 SMT。
EPYC 上还有 `rb-same-ccd` / `rb-other-ccd`。embedding 默认 `--kv-swapin-frac 0.15`。

数据：`interference_bench.json`（主套件）、`interference_followup.json`（slotted 修正 + 带宽扫描）、`rebuild_profile.json`。
汇总：`python summarize_interference.py [--inp ...]`。六面板附录：`cpu-dense-interference/`。
所有数字为 3 轮中位数，每轮 8 s，200 iter/s。

## 平台注意

按节点归档：`data/<host>_<cpu>/`。`probe_*.json` 里 `healthy=false` 的绝对值不要写进论文。

- **gpu25 / EPYC 7513**（健康）：~1.9 GHz，单核 memcpy ~23 GB/s。CCD = 4 物理核共享 L3。
  论文 C1 引用 `data/gpu25_epyc7513/`。167998 部分 cpuset 参考点在 `data/gpu25_epyc7513_partial_cpuset_167998/`。
- **gpu14 / Xeon 6438Y+**：空着但被平台限到 ~0.2 GHz（memcpy ~2 GB/s，`healthy=false`）。
  只看通道排序和线程曲线形状，绝对值不要写进论文。168040 写入 `data/gpu14_xeon6438y+/`。
- **gpu13 / Xeon 限频**：有效 ~0.5 GHz。只留在 `data/gpu13_xeon_throttled_*`。

`apply_cpu_layout` / `rebuild_layout` 读 `/sys/.../cache/index3/shared_cpu_list`，
不再写死核号。serve 占一个 LLC；rebuild 永不进该组及其 SMT。空的 `remote` / `same-ccd`
场景会自动跳过（64 核 slurm 常只覆盖一个 socket）。

## 健康节点绝对值（gpu25 EPYC 7513，A100，168049 CCD 感知）

serve 钉在一个 CCD 的 4 个物理核（0-3）；rebuild 在其他 CCD（8-31）。`--kv-swapin-frac 0.15` 所以 xfer p99 有换入尾巴。

| 路径 | CPU gather | H2D / UVA | GPU | e2e p50 | e2e p99 | 重算 用户/s |
|---|---|---|---|---|---|---|
| torch gather | 0.35 | 0.37 | 1.34 | 2.11 | 3.00 | — |
| NT-store gather | 0.45 | 0.22 | 1.34 | 2.05 | 2.94 | — |
| UVA | 0 | 0.25 | 1.34 | 1.62 | 2.51 | — |
| 共核 `rb-shared` | 0.41 | 0.37 | 1.34 | 2.19 | 3.82 | 16.0 |
| 同 CCD `rb-same-ccd` | 0.32 | 0.37 | 1.34 | 2.08 | 3.15 | 7.6 |
| 其他 CCD | 0.32 | 0.37 | 1.34 | 2.07 | 3.03 | **23.9** |
| UVA + 共核 | 0 | 0.24 | 1.34 | 1.62 | 2.51 | 18.1 |
| isolated-nt | 0.46 | 0.22 | 1.34 | 2.05 | 2.94 | 20.5 |
| **isolated-uva** | 0 | 0.24 | 1.34 | **1.61** | **2.56** | **24.2** |

UVA 把共核通道关掉（Δp99 ≈ 0）。CCD 打包之后 torch 共核只剩 +0.8 ms p99（167998 跨 CCD 时是 +22 ms）。
EPYC 上 bf16 无 AMX：0.05 用户/s，不要开。

## 167998 部分 cpuset 参考（serve 核跨 CCD，无 kv-swapin）

一次 serve iteration：8 用户 × (32 新 token + 512 候选) = 4352 行 × 1 KiB，8 GiB host 表；
GPU 5 层 HSTU-like，KV L=2048 常驻 HBM。数字是 3 轮中位数。

| 路径 | CPU gather | H2D / UVA | GPU | e2e p50 | e2e p99 |
|---|---|---|---|---|---|
| `torch.index_select` → pinned → H2D | 0.23 | 0.36 | 1.34 | 1.95 | 2.04 |
| NT-store gather → H2D | 0.33 | 0.20 | 1.34 | 1.90 | 1.98 |
| UVA：GPU 直接读 host 表 | 0 | 0.25 | 1.33 | 1.62 | 1.64 |

| 通道 | Δe2e p50 | Δe2e p99 | 重算 用户/s |
|---|---|---|---|
| 共核 `rb-shared` | +9.78 | **+22.5** | 0.78 |
| SCHED_IDLE | −0.01 | −0.06 | 0.82 |
| SMT 兄弟 | +0.06 | +0.12 | 0.93 |
| 同 socket 其他 CCD | −0.01 | +0.06 | **19.1** |
| 8 线程 | 0.00 | +0.08 | 19.0 |
| slotted copy | +0.02 | +0.04 | — |
| bulk copy 2 GB/s | −0.01 | +0.30 | — |
| naive（共核 + torch + bulk） | +5.30 | +23.5 | 2.28 |
| isolated-nt | −0.06 | +0.21 | 20.0 |
| isolated-uva | 0.00 | +0.02 | **20.8** |

UVA 几乎关掉共核通道（`uva-rb-shared` Δp99 +0.04）。NT 偶发 10 ms 出现在 serve 核跨 CCD 时；
CCD 绑定 + `GOMP_CPU_AFFINITY` 之后 followup 的 `isolated-nt` 回到 ~2.2 ms p99。

## gpu13 限频机上的相对排序（不要引用绝对值）

一次 serve iteration：8 用户 × (32 新 token + 512 候选) = 4352 行 × 1 KiB，从 8 GiB host 表取；
GPU 侧 5 层 HSTU-like，KV L=2048 常驻 HBM。

| 路径 | CPU gather | H2D / UVA | GPU | host 其他 | e2e p50 | e2e p99 |
|---|---|---|---|---|---|---|
| `torch.index_select` → pinned → H2D | 1.19 | 1.52 | 1.64 | 0.27 | 4.64 | 6.5 |
| NT-store gather → H2D | 1.19 | 0.38 | 1.64 | 0.29 | 3.56 | 6.1 |
| UVA：GPU 直接读 host 表 | 0 | 0.51 | 1.57 | 0.23 | 2.32 | 6.2 |

60% 的请求时间在 host 侧（gather + H2D），正是 CPU 重算争抢的资源。

**DMA 脏行惩罚**：CPU 刚写完的 pinned buffer 做 H2D，cache 行还在各核 L2 里是 Modified，DMA 每行都要 snoop。
4.25 MiB：干净 0.40 ms，4 线程写完 1.61 ms，`clflushopt` 后 0.40 ms，NT store 写 0.45 ms。
Green KV 10 MiB blob 同理：普通 pack 后 H2D 1.97 ms，NT pack 0.85 ms。

## 单用户 CPU 重算 breakdown（L=1024，5 层，最后一层只算 KV，24 线程 fp32，138 ms）

| UVQK GEMM | attention | out GEMM | last KV GEMM | LN+逐元素 | pack bf16 | 写 ring | 历史 gather |
|---|---|---|---|---|---|---|---|
| 39 | 39 | 34 | 6 | 9 | 6 | 1.5 | 2.5 |

GEMM 57%、attention 29%：计算密集，自身 DRAM 流量 <1 GB/s。8 线程 249 ms（每核效率是 24 线程的 1.66×）。
无 AMX（内核 5.4）时 bf16 比 fp32 慢 1.3–1.5×。实际 Green KV 产出 6–7 用户/s × 10 MiB ≈ 0.07 GB/s：
PCIe 带宽不是瓶颈，问题是时序和争用。

## 干扰通道（Δ = 相对同 gather 方式的基线，ms）

| 通道 | 场景 | Δe2e p50 | Δe2e p99 | 重算 用户/s | 机制 |
|---|---|---|---|---|---|
| 共核 | rebuild 24t 在 0-23（含 serve 核） | +1.37 | **+30.8** | 0.81 | OMP 静态分块：serve gather 等被抢占的线程；rebuild 自己也慢 8× |
| 共核 + SCHED_IDLE | 同上，rebuild SCHED_IDLE | +0.01 | +0.8 | **0.05** | serve 安全，但 rebuild 线程组被落在 serve 核上的线程拖死 |
| SMT 兄弟 | rebuild 在 64-87 | +0.15 | +1.5 | 5.7 | 共享 L1/L2/端口，gather +24% |
| 同 socket 独立核 | 24t 在 8-31 | +0.32 | +0.8 | 6.4 | LLC/DRAM/uncore，gather +18% |
| 同 socket 限线程 | 8t 在 8-15 | +0.02 | +0.8 | 3.75 | 58% 吞吐，p50 无感 |
| 远端 socket | 24t 在 40-63 | +0.02 | +0.03 | **7.0** | 独立 LLC/内存控制器 |
| DRAM 带宽 | memcpy 3.6 / 5.7 / 7.0 / 11 GB/s | +0.13 / +0.63 / +1.58 / +6.4 | | | gather 延迟型随机访存，过拐点后陡升 |
| 同上，UVA | 4.1 / 6.4 / 7.3 / 11 GB/s | +0.46 / +0.91 / +1.44 / +2.29 | | | DMA/UVA 读 DRAM 也变慢，但无 CPU 放大 |
| copy engine | bulk 2 GB/s（10 MiB/op） | +0.54 | +0.8 | | serve H2D 排在 Green 拷贝后面；DMA 读 DRAM |
| | burst / paced（64-token 页） | +0.55 / +0.51 | +0.8 / +0.6 | | 只拆页不对齐时序，没有用 |
| | slotted（serve H2D 之后、graph 发射之后入队） | +0.05 | −0.25 | | 拷贝落在 GPU 计算窗口里 |
| host 发射 | slotted 但在 `graph.replay()` 之前入队 | +0.32（GPU 段 +0.28；未合并页时 +1.0） | | | 每次 `copy_` host 开销 ~0.2 ms，推迟 graph 发射 |

## gpu13 端到端（限频，仅看阶梯形状）

| 配置 | e2e p50 | e2e p99 | 重算 用户/s |
|---|---|---|---|
| naive：torch gather，rebuild 共核，bulk copy 线程共核 | 14.85 | 47.5 | 0.75 |
| 基线（torch gather，无重算） | 4.64 | 6.5 | – |
| isolated-nt：NT gather，rebuild 8t 同 socket + NT pack，slotted | 3.85 | 8.1 | 3.85 |
| isolated-uva：UVA，rebuild 24t 同 socket + NT pack，slotted | 2.63 | 6.6 | 7.6 |
| **isolated-uva-remote**：UVA，rebuild 24t 远端 socket + NT pack，slotted | **2.34** | **5.5** | 6.9 |
| UVA 基线（无重算） | 2.32 | 6.2 | – |

## 怎么做（按收益排序）

1. **进程级隔离 + cpuset**。rebuild 必须是独立进程（独立 OMP 池、调度类）。serve 线程所在物理核及其 SMT 兄弟永不给 rebuild。
   不要指望 SCHED_IDLE + 静态 OMP 去“捡空闲核”：要捡就用小任务/动态调度的单独 harvest 线程。
2. **把 embedding gather 移出 CPU 关键路径**。host 表 `cudaHostRegister` 后 GPU 直接 gather（UVA）：
   不占 CPU 核、不吃 LLC，e2e 4.64→2.32 ms，对 rebuild 只剩 DRAM 带宽一个通道。热行可再放 HBM cache，UVA 只读 miss。
   必须 CPU gather 时，用 NT store 写 staging（`cpu_kernels/host_copy.py`），H2D 1.52→0.38 ms。
3. **重算放在哪**。优先非 GPU 本地 socket，或同 socket 少线程（8t：p50 无感，58% 吞吐）。
   总干扰 = Δ × 重算持续时间，所以看“每用户干扰”：8t 是 24t 的 ~1/10。
4. **管住 DRAM 带宽**——剩余的主通道。有 resctrl 时：MBA 限 rebuild 核带宽，CAT 给 serve 留 LLC way（本机内核 5.4 未挂载 resctrl，无法验证）。
   否则用 `controller.py` 的 AIMD 调 rebuild 线程数/占空比，信号用 serve gather p50（最先动）。
5. **Green KV H2D**：NT store pack 进 ring（copy engine 占用 −57%）；serve H2D 事件之后、`graph.replay()` 之后入队，
   每 iteration 页数不超过 GPU 计算窗口，同用户连续页合并成一次拷贝；copy agent 不要是 serve 核上的 Python 线程。
6. **降低重算本身成本**：GEMM 57% + attention 29%；有 AMX 的内核（≥5.16）再用 bf16。

## 复现

```bash
python bench_interference.py --uva --seconds 8 --repeats 3                       # 主套件 ~35 min
python bench_interference.py --uva --suite followup --seconds 8 --repeats 3 \
    --out interference_followup.json                                             # ~25 min
python profile_rebuild.py --cpus 8-31 --threads 8,24
python summarize_interference.py
python ../../results/paper_figures/dense-method/plot_appendix_bench.py
```

核布局由 `topology.rebuild_layout` 按本机 LLC/CCD 和 slurm cpuset 计算。
旧的 `bench_isolation.py` 把 CPU 负载放在 serve 进程的线程里（共享 GIL 和 OMP 池），其结果不反映真实干扰。

```bash
sbatch scripts/cpu_dense_update/run_paper_suite.slurm
# EPYC / A100:
sbatch --partition=short --gres=gpu:a100:1 --cpus-per-task=64 --time=03:00:00 \
  scripts/cpu_dense_update/run_paper_suite.slurm
```
