# KV–Embedding GPU 显存划分分析

单节点与多节点下 ML20M 生产规模的 **KV cache** 与 **Embedding** 显存划分与延迟权衡分析（KV–Embedding GPU Memory Tradeoff）。

---

## 系统结构

仿真器采用分层模型，数据流与模块关系如下：

```
Request
   ↓
EmbeddingModel          KVCacheModel
   （表大小 / lookup）      （KV 大小 / 命中·重算延迟）
   ↓                           ↓
MemoryModel                    LatencyModel
   （显存预算与 partition）       （端到端延迟组合：KV + EMB，依赖上述两模型）
   ↓                           ↓
Simulator（partition_analysis 脚本：sweep α、命中率、调 LatencyModel、画图）
```

- **α (alpha)**：可用于推理的显存中，分配给 **Embedding** 的比例（0–1），剩余分配给 **KV cache**。
- 目标：在有限 GPU 显存下，分析 **KV 命中率** 与 **Embedding 命中率** 的权衡，以及其对端到端延迟的影响。

---

## 模块说明

| 模块 | 文件 | 职责 |
|------|------|------|
| **KVCacheModel** | `kv_cache_model.py` | 序列长度相关的 KV cache 大小与延迟（命中 / 重算）。 |
| **EmbeddingModel** | `embedding_model.py` | Embedding 表大小、单次 lookup 字节数、基于带宽的 lookup 延迟。 |
| **MemoryModel** | `memory_model.py` | GPU 显存预算与划分：总显存、模型开销、可用显存；`partition(α)` 得到 EMB/KV 分配；`kv_capacity`、`embedding_capacity` 估计容量。 |
| **LatencyModel** | `latency_model.py` | 端到端请求延迟组合：依赖 KVCacheModel 与 EmbeddingModel，按 KV/EMB 命中率与 hot_req_share 计算总延迟；不包含具体公式，仅组合。 |
| **分析脚本** | `partition_analysis.py` | 实验运行器：sweep α、命中率估计、通过 LatencyModel 算延迟、画图与 CSV；不含延迟公式。 |

- **kv_cache_model.py**：仅提供 KV 大小与 KV 延迟公式（hit / recompute）。
- **embedding_model.py**：仅提供表大小与 lookup 延迟。
- **memory_model.py**：仅做显存预算与划分，可与 `KVCacheModel`、`EmbeddingModel` 组合使用。
- **latency_model.py**：仅做端到端延迟组合，依赖 KV 与 Embedding 模型，与 partition 脚本解耦。

---

## 用法

在 `simluator-claude/` 目录下执行：

```bash
python partition_analysis.py
```

（需先安装依赖，见下方。）

---

## 输出

- **图片**（`figures/`）：
  - `fig1_regime_map.png` — 划分 regime 热力图（α* 随 n_nodes × hot_req_share）
  - `fig2_alpha_vs_nodes.png` — α* 随节点数变化
  - `fig3_alpha_vs_hrs.png` — α* 随 hot_req_share 变化
  - `fig4_seqlen_effect.png` — 序列长度对 α* 与延迟的影响
  - `fig5_latency_curves.png` — 典型配置下的延迟–α 曲线

- **数据**（`results/`）：
  - `grid_regime.csv`
  - `alpha_vs_nodes.csv`
  - `alpha_vs_hrs.csv`
  - `seq_effect.csv`

---

## 依赖

```bash
pip install numpy matplotlib pandas
```

---

## 代码入口

- **实验与绘图**：**`partition_analysis.py`**（sweep、命中率、调 LatencyModel、出图与 CSV）。
- **模型**：**`kv_cache_model.py`**、**`embedding_model.py`**、**`memory_model.py`**、**`latency_model.py`**。
