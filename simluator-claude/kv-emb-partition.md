# KV–Embedding GPU 显存划分分析

在单节点与多节点场景下，分析 **KV cache** 与 **Embedding** 的 GPU 显存划分（\( \alpha \)）如何影响 **KV/Embedding 命中率**，并最终影响 **端到端推理延迟**。

- **核心决策变量 \(\alpha\)**：可用于缓存的 GPU 可用显存（`gpu_total_gb - model_overhead_gb`）中，分给 **Embedding cache** 的比例（0–1）。剩余 \(1-\alpha\) 分给 **KV cache**。
- **核心输出**：在给定 \(n\_nodes\)、`hot_req_share`、`seq_len` 等条件下的最优 \(\alpha^\*\)（最小化总延迟），以及对应的 regime（all-KV / split / all-EMB）。

---

## 计算流程概览（延迟与分片怎么算）

整体顺序：**显存划分 → 分片（每 GPU 负责多少）→ 命中率 → 延迟组合**。

1. **显存划分（单 GPU）**  
   可用显存 `available_gb = gpu_total_gb - model_overhead_gb`，按 \(\alpha\) 分配：
   - `emb_alloc_gb = available_gb * alpha`
   - `kv_alloc_gb  = available_gb * (1 - alpha)`

2. **分片（多节点时每 GPU 负责多少）**  
   - **KV**：总 hot user 数 `n_hot_total = n_users_total * hot_user_pct`，在多节点上均匀分摊到每张 GPU：
     - `n_hot_per_gpu = n_hot_total / (n_nodes * num_gpus_per_node)`
     - 即每张 GPU 只负责缓存「自己那一份」hot user 的 KV；KV 预算 `kv_alloc_gb` 能容纳多少份，就决定了 KV 命中率。
   - **Embedding**：热点 embedding 总量 = `total_embedding_gb * hotspot_fraction`（如 top-10% 物品）。每 GPU 需要覆盖的热点容量（用于和 `emb_alloc_gb` 比较）：
     - `hotspot_emb_per_gpu = total_embedding_gb * hotspot_fraction / num_gpus_per_node`
     - 这里按**每节点 GPU 数**均分，不乘 `n_nodes`（当前实现是单节点视角：每节点内各 GPU 平分热点子集）。

3. **命中率**  
   - **KV 命中率**：用 Zipf 近似——能缓存的 hot user 比例 `frac = min(1, (kv_alloc_gb / kv_sz_gb) / n_hot_per_gpu)`，则 `kv_hit = frac ** kv_zipf_exp`（实现里用 `kv_zipf_exp`，默认 0.6）。  
   - **Embedding 命中率**：`frac = min(1, emb_alloc_gb / hotspot_emb_per_gpu)`，则 `emb_hit = top10_coverage * min(1, frac ** zipf_exp)`。

4. **端到端延迟（ms）**  
   - KV 期望延迟：`kv_lat = kv_hit * kv_hit_ms + (1 - kv_hit) * kv_recompute_ms`（其中 hit/recompute 随 `seq_len` 线性缩放）。  
   - Embedding 期望延迟：hit 部分固定为 HBM 带宽模型得到的 lookup 延迟；miss 部分按比例加 PCIe 全量传输：`emb_lat = emb_lookup_hit + (1 - emb_hit) * emb_full_miss`。  
   - 总延迟（按 hot 请求占比加权 KV）：`lat = emb_lat + hot_req_share * kv_lat`。

因此：**分片** = 多节点下每 GPU 负责的 hot user 数 / 热点 embedding 容量；**延迟** = 由 \(\alpha\) 得到显存划分 → 得到命中率 → 再代入上述 KV/EMB 期望延迟公式得到端到端延迟。

---

## 代码结构（与当前实现一致）

```
Request (seq_len, hot_req_share)
        ↓
  KVCacheModel         EmbeddingModel
 (size/latency)      (bytes/latency)
        ↓                  ↓
     LatencyModel  (组合得到 E2E 延迟)
        ↑
   MemoryModel  (available_gb 与 α 划分)
        ↑
PartitionModel (把“显存划分”→“命中率”)
        ↑
partition_analysis.py (实验 runner：扫 α、求 α*、写 CSV)
        ↓
plotter.py (读 DataFrame 画图)
```

---

## 模块职责

| 模块 | 文件 | 职责（简述） |
|------|------|--------------|
| **KVCacheModel** | `kv_cache_model.py` | KV cache **大小** 与 **hit/recompute 延迟**（随 `seq_len` 线性缩放）。 |
| **EmbeddingModel** | `embedding_model.py` | Embedding lookup **读取字节数** 与 **HBM 带宽模型延迟**（`bytes / gpu_bandwidth`）。 |
| **MemoryModel** | `memory_model.py` | GPU 显存预算与 `partition(α)`；以及容量工具函数（`kv_capacity`、`embedding_capacity`）。 |
| **LatencyModel** | `latency_model.py` | 端到端延迟组合（KV hit/recompute + Embedding hit/miss），并用 `hot_req_share` 对 KV 成本加权。 |
| **实验入口** | `partition_analysis.py` | 配置加载、命中率估计（`PartitionModel`）、扫 \(\alpha\) 求 \(\alpha^\*\)、产出 CSV，并调用 `plotter.py` 出图。 |
| **绘图** | `plotter.py` | 所有 figure 生成；不直接依赖模型类，仅消费 DataFrame / runner。 |

---

## 模型与公式（实现对应）

### 1) 显存预算与划分（`MemoryModel`）

- **可用显存（GB）**：`available_gb = gpu_total_gb - model_overhead_gb`
- **划分**：
  - `emb_alloc_gb = available_gb * alpha`
  - `kv_alloc_gb  = available_gb * (1 - alpha)`

> 说明：`config/hardware.yaml` 里虽然有 `avail_gb`，但当前实现以 `gpu_total_gb - model_overhead_gb` 为准（`MemoryModel.available_gb`）。

### 2) KV 大小与 KV 延迟（`KVCacheModel`）

- **KV 大小（bytes）**：
  \[
  \text{KV\_bytes} = L \cdot H \cdot \text{seq\_len} \cdot D \cdot 2 \cdot \text{dtype\_bytes}
  \]
  其中 \(L\)=layers、\(H\)=heads、\(D\)=head\_dim，系数 2 表示 K+V。
- **KV hit / recompute 延迟（ms）**：以 `seq_ref=14000` 的参考点线性缩放（默认 hit=2ms、recompute=10ms@14k）。

### 3) 命中率估计（`PartitionModel`）

- **Embedding 命中率**（Zipf power-law 近似，热点覆盖 `top10_coverage`）：
  - 每 GPU 需要覆盖的热点 embedding 容量：`hotspot_emb_per_gpu = total_embedding_gb * hotspot_fraction / num_gpus_per_node`
  - 显存能覆盖的比例：`frac = min(1, emb_alloc_gb / hotspot_emb_per_gpu)`
  - 命中率：`emb_hit = top10_coverage * min(1, frac ** zipf_exp)`（并 clip 到 [0,1]）

- **KV 命中率**（Zipf 近似：缓存 top-frac 的 hot user 覆盖更多请求）：
  - 单用户 KV 大小（GB）：`kv_sz_gb = kv_model.size(seq_len) / 1024**3`
  - 每 GPU 负责的 hot user 数：`n_hot_per_gpu = n_hot_total / (n_nodes * num_gpus_per_node)`
  - 能缓存的 hot user 比例：`frac = min(1, (kv_alloc_gb / kv_sz_gb) / n_hot_per_gpu)`
  - 命中率：`kv_hit = frac ** kv_zipf_exp`（并 clip 到 [0,1]）。配置项 `kv_zipf_exp`（默认 0.6）控制边际收益曲线。

### 4) 端到端延迟组合（`LatencyModel`）

- 每请求 embedding 索引数：`num_indices = seq_len * n_emb_tables`；读取字节数 `lookup_bytes = num_indices * emb_dim * emb_dtype_bytes`。
- **KV 期望延迟（ms）**：  
  `kv_hit_ms`、`kv_recompute_ms` 由 `KVCacheModel` 按 `seq_len` 线性缩放（参考点 seq_ref=14000）。  
  \[
  \text{kv\_lat} = \text{kv\_hit} \cdot \text{kv\_hit\_ms} + (1 - \text{kv\_hit}) \cdot \text{kv\_recompute\_ms}
  \]
- **Embedding 期望延迟（ms）**：  
  hit 时仅 GPU HBM 读取：`emb_lookup_hit = lookup_bytes / gpu_bandwidth * 1000`；  
  full miss 时按 PCIe 带宽算传输：`emb_full_miss = lookup_bytes / (pcie_bw_gibps * 1024**3) * 1000`。  
  \[
  \text{emb\_lat} = \text{emb\_lookup\_hit} + (1 - \text{emb\_hit}) \cdot \text{emb\_full\_miss}
  \]
- **总延迟（ms）**：KV 部分按 hot 请求占比加权。  
  \[
  \text{lat} = \text{emb\_lat} + \text{hot\_req\_share} \cdot \text{kv\_lat}
  \]

### 5) Embedding 带宽标定（`partition_analysis._build_models`）

为了让 embedding hit 延迟与观测值对齐，代码会用 `lat_emb_hit_ms` 在参考 `seq_hot_mean` 处反推出 GPU HBM 带宽：

- `ref_num_indices = n_emb_tables * seq_hot_mean`
- `emb_lookup_bytes = ref_num_indices * emb_dim * emb_dtype_bytes`
- `gpu_bandwidth_bytes_per_s = emb_lookup_bytes / lat_emb_hit_ms * 1000`

---

## 配置（`simluator-claude/config/*.yaml`）

默认读取 `config/` 目录下四个文件（也可以在代码层面通过 `config_path` 覆盖）：

- **`hardware.yaml`**
  - `num_gpus_per_node`, `gpu_total_gb`, `model_overhead_gb`, `pcie_bw_gibps`
- **`dataset.yaml`**
  - `total_embedding_gb`, `hotspot_fraction`, `top10_coverage`, `zipf_exp`（EMB 命中率 Zipf 指数）, `kv_zipf_exp`（KV 命中率 Zipf 指数）
  - `n_users_total`, `hot_user_pct`
  - `n_emb_tables`, `emb_dim`, `emb_dtype_bytes`, `lat_emb_hit_ms`
- **`model.yaml`**
  - `kv_num_layers`, `kv_num_heads`, `kv_head_dim`, `kv_dtype_bytes`
- **`experiment.yaml`**
  - 扫描轴：`node_list`, `hrs_list`, `seq_range`
  - 网格搜索：`alpha_steps`
  - regime / split 可视化阈值：`regime_tol`, `split_alpha_lo`, `split_alpha_hi`, `boundary_node_label`

---

## 运行方式

在 `simluator-claude/` 目录下执行：

```bash
pip install -r requirements.txt
python partition_analysis.py
```

---

## 输出

- **图片**（`figures/`）：
  - `fig1_regime_map.png`：\(\alpha^\*\) 在 \(n\_nodes \times hot\_req\_share\) 网格上的热力图/分区 regime
  - `fig2_alpha_vs_nodes.png`：\(\alpha^\*\) 随节点数变化（多条 `hrs_lines` 曲线）
  - `fig3_alpha_vs_hrs.png`：\(\alpha^\*\) 随 `hot_req_share` 变化（多条 `node_lines` 曲线）
  - `fig4_seqlen_effect.png`：`seq_len` 对 \(\alpha^\*\) 与最优延迟的影响
  - `fig5_latency_curves.png`：选定 case 下的 latency–\(\alpha\) 曲线（并标出最优点）

- **数据**（`results/`）：
  - `grid_regime.csv`、`alpha_vs_nodes.csv`、`alpha_vs_hrs.csv`、`seq_effect.csv`

---

## regime 定义（实现对应）

- `ExperimentRunner.regime(alpha)` 使用 `regime_tol`：
  - `alpha <= tol` → `all-KV`
  - `alpha >= 1 - tol` → `all-EMB`
  - 否则 → `split`
- `plotter.py` 的色带与标签使用 `split_alpha_lo/split_alpha_hi`（用于“图上的 split 区间”）。
