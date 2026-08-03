# HSTU KV Cache 与 Embedding 热更新：现状分析与未来方向

> 整理日期：2026-07-20  
> 范围：vanilla HSTU、Layer-0 精确投影贡献缓存、版本化 bounded-stale、content-KV 变体、Taylor 与 selective / near-window recompute  
> 代码主线：`main`（生产 HSTU）；实验实现主要在分支 `cxl0` / commit `4476e26`（及 stash）
>
> 生产联动设计详见：[HSTU Embedding–KV 联动更新设计](hstu_embedding_kv_linked_update_design.md)

---

## 1. 问题定义

标准 HSTU / Transformer 的 KV cache 假设是：

> 历史 token 输入不变 → 各层 K/V 可复用；只在序列尾部 append。

推荐场景还有另一类更新：

> **中间（或任意历史）item 的 embedding 被微调 / 热更新**，旧 KV 是否还能用？如何精确或近似刷新？

核心矛盾：

| 障碍 | 说明 |
|------|------|
| 加性位置编码 | \(x=e+P\) 后再 UVQK → 最终 \(K=f(e,\mathrm{pos})\)，无法建单一 `item→KV` 表；但 Layer-0 的 UVQK **投影贡献**可精确分解 |
| 多层残差 | Layer \(\ell\) 的 K/V 依赖上一层 hidden；改位置 \(i\) 的 emb 会污染所有 \(j\ge i\) 的深层状态 |
| 侧特征 | action / context / rating 若混进同一 \(x\) 再投 K/V，进一步破坏 item-only 表 |

---

## 2. 原版 HSTU 框架（对照基线）

### 2.1 Research HSTU（`generative_recommenders/research/modeling/sequential/`）

```
item_id
  → E[id] = e
  → x = √d·e + P[pos]          # LearnablePositionalEmbedding
  → 每层 STU:
       LN(x) → UVQK 一次投影 → split → U,V,Q,K
       score = Q·K + RAB(Δpos, Δt)   # 时间主要在这里
       A = silu(score)/N ⊙ mask
       out = Out(U, A) + residual
```

要点：

- **绝对位置**：加进 embedding，影响全部 Q/K/V/U  
- **时间 / 相对位置**：`RelativeBucketedTimeAndPositionBasedBias`，加在 attention **分数**上（RAB）  
- **生产侧**（`HSTUPositionalEncoder` / `pt_position.py`）：位置 + time bucket 都会加性混入 embedding，更重

### 2.2 单层 UVQK（原版）

同一输入向量投出四个角色：

\[
[U,V,Q,K]=\phi(\mathrm{LN}(x)W),\quad x=e+P+\cdots
\]

| 符号 | 作用 |
|------|------|
| Q | 当前 token「怎么问」 |
| K | 历史 token「怎么被检索」 |
| V | 匹配后贡献的内容 |
| U | HSTU 门控（不进 QK 打分） |

### 2.3 位置敏感性实证

`results/kv_cache_pipeline/phase2_position_sensitivity.json`：

| 设定 | 同一 item 不同位置的 Layer0 K 平均 cosine |
|------|------------------------------------------|
| 带加性位置 | ≈ **0.984**（位置相关） |
| 去掉加性位置 | ≈ **1.000**（位置无关） |

结论：vanilla 下 **不能** 精确维护全局 `item→最终 KV` 表，但这不等于 item 相关的 Layer-0 投影计算完全不可复用。

### 2.4 Layer-0 精确投影贡献分解（新主线）

生产 Layer-0 输入是 additive branches：

\[
x=\alpha c_{\rm item}+\alpha a_{\rm action}
  +\alpha z_{\rm additional}+p_{\rm pos}+t_{\rm time},
\qquad \alpha=\sqrt d.
\]

对当前 `LayerNorm → UVQK`：

\[
z=\mathrm{LN}_{\gamma,\beta}(x)W+b
\]

定义：

\[
P_r=(z_r\odot\gamma)W,\quad g=\gamma W,\quad h=\beta W+b,
\]

则可精确重排为：

\[
\boxed{
z=\frac{\sum_rP_r-\mu(x)g}
{\sqrt{\operatorname{var}(x)+\epsilon}}+h
}
\]

因此可全局缓存：

\[
\big(c_{\rm item}[id],P_{\rm item}[id]\big),
\]

embedding 更新后直接运行 content MLP 并重建该 item 的投影行；不需要 Taylor，也不改变 vanilla HSTU 数学。

边界：

- 缓存的是 **UVQK pre-activation contribution**，不是最终 K/V；
- 在线仍需原始分支重建 \(x\) 并计算 mean/variance；
- 实数数学严格等价，BF16/FP16 因运算顺序变化只保证容差 parity；
- 只能降低 Layer-0 UVQK 计算，不能消除 attention 后缀和 Layer-1+ 的级联失效。

---

## 3. Content-KV 架构族（实验变体）

统一思想：**K/V 只依赖可表化的 content；位置 / 时间后置。**

\[
\begin{aligned}
c &= \sqrt{d}\,e &&\text{（可加 MLP}_c\text{）}\\
x &= c + P &&\text{（rope 模式可去掉加性 }P\text{）}\\
Q,U &\leftarrow \phi(\mathrm{LN}(x)W)\\
K,V &\leftarrow \phi(\mathrm{LN}(c)W)
\end{aligned}
\]

实现位置（`cxl0`）：`hstu.py` 的 `_compute_uvqk`；preprocess 额外返回 `content_embeddings`。

### 3.1 变体对照

| 模式 | K/V 来源 | 位置怎么进 | 全局表 |
|------|----------|------------|--------|
| `none`（baseline） | full \(x=e+P\) | 加性进 UVQK | ❌ |
| **`itemkv`** | content \(c\) | 加性 \(P\) 只进 Q/U | ✅ Exact |
| **`rope`** | content；存 pre-RoPE \(K_c\) | 去掉加性 \(P\)；gather 后 RoPE(Q/K) | ✅ Exact |
| **`delta_k`** | \(K=K_c+\Delta_K[\mathrm{pos}]\) | \(\Delta_K\) 在线加 | ✅（存 \(K_c,V\)） |
| **`strong_bias`** | 同 itemkv | 加大 RAB 权重补位置 | ✅ Exact |

`content_kv_modes = {itemkv, rope, delta_k, strong_bias}`。

### 3.2 L0-only vs all-layers

```
L0-only itemkv:
  L0: K,V ← c；Q,U ← x；+RAB(time)
  L1+: 标准 HSTU，K,V ← hidden

itemkv-alllayers:
  每一层: K,V ← c；Q,U ← 当前 hidden；+RAB(time)
  推理: 每层一张 T_ℓ[id]=(K,V)
```

| | L0-only | all-layers |
|--|---------|------------|
| 语义 | L0 像 item memory；深层仍是 self-attn | 每层像「Q 查固定 item 表」（偏 cross-attn） |
| 可表范围 | 仅 L0 Exact | 全层 Exact |
| 是否像原版深层 HSTU | 较接近 | **语义上更激进 / 更别扭** |
| 配置 | `kv_cache_mode=itemkv` | 同上 + `kv_cache_all_layers=True` |

**当前共识：主方案应用 L0-only；all-layers 作消融，不作默认真理。**

### 3.3 时间信息是否还在？

在：research 原版时间本就主要靠 **每层 RAB(\(\Delta t\))**。  
content-KV **没有删 time**；只是不让 time 写进可缓存的 K/V。  
深层仍通过：（1）本层 RAB；（2）残差里上一层输出，继续吃到 time。

### 3.4 Preprocess / Action / Context（等价约束）

若要保持「表 = \(f(\mathrm{id})\)」：

| 组件 | 建议 |
|------|------|
| content MLP | 只吃 item → 算进表 |
| action | 默认只进 Q/U；或复合键 `(id, action)` |
| context 前缀 | 单独算 / 短 cache，attn 时与 item 段拼接 |
| 绝对位置 | 进 Q/U，或改 RoPE / RAB，**禁止**进 content→KV |
| 时间 | 继续 RAB |

---

## 4. 推理侧：全局表与刷新策略

### 4.1 全局 Item KV 表

`GlobalItemKVTable`（`cxl0: research/inference/global_item_kv.py`）：

\[
T[\mathrm{id}]=(K,V)
\]

- `itemkv`：直接 gather  
- `rope`：存 pre-RoPE \(K_c\)，gather 后按位置旋转  
- 在线：`encode_with_global_item_kv`；与同架构 full encode 应对齐（实验中 ΔHR≈0）

`itemkv_independence.json`：不同位置同一 item 的 K，cosine ≈ **1.0**（pass）。

### 4.2 Embedding 更新后的策略谱

| 策略 | 含义 | 精确？ |
|------|------|--------|
| **rebuild 脏 item 行** | 用新 emb 重算 \(T[\mathrm{id}]\) | Exact（content-KV） |
| **stale** | 表不动 | 近似下界 |
| **Taylor** | \(K\leftarrow K+J_K\Delta e\) | 小漂移近似 |
| **near_window** | 表更新 + 最近 W 个 token 精确重算 | 混合 |
| **selective recompute** | 按 attn mass (± drift) 重算 top-\(r\%\) | 混合 |
| **full encode** | 不用表 / 全序列重算 | Oracle |

### 4.3 Taylor 做法回顾

公式（在 itemkv 上）：

\[
K(e+\Delta e)\approx K(e)+J_K(e)\Delta e,\quad
V(e+\Delta e)\approx V(e)+J_V(e)\Delta e
\]

- Jacobian：对 UVQK 路径 autograd（逐元素 backward）  
- 代码：`taylor_item_kv.py`（stash / cxl0）

**评价：**

- 设定合理（必须挂在 content-KV 上）  
- 小步准、大跳崩（符合一阶展开）  
- 当前 Jacobian 实现往往 **比直接 rebuild 更贵** → 作动机/分析可以，作系统主路径需闭式 / 低秩 / 热 item 限定

---

## 5. 实验结果摘要（ml-1m，HR@10）

> 不同跑次 baseline 略有差异；下列为仓库内已落盘结果。相对比较比绝对数值更重要。

### 5.1 架构精度（改 bias 的代价）

| 变体 | Baseline HR@10 | 变体 HR@10 | Δ |
|------|----------------|------------|---|
| itemkv **L0-only**（fix_smoke） | 0.3096 | **0.3047** | ≈ **−0.5pt** |
| itemkv **all-layers** | 0.2983 | 0.2876 | ≈ −1.1pt |
| itemkv all-layers（fix_smoke） | 0.3096 | 0.2900 | ≈ −2.0pt |
| rope all-layers | 0.2983 | 0.2871 | ≈ −1.1pt |

解读：L0-only 掉点小；all-layers 掉点大 → 与「深层语义改动强度」一致。

### 5.2 表路径等价性

- content-KV 下：`global_kv` gather 路径 vs 同架构 full encode，指标对齐（Δ≈0）  
- 与 **vanilla baseline** 的 gap 是架构差，不是 cache bug

### 5.3 训练期 emb / KV 漂移与 Taylor

Live run（burn-in 后）：

| 量 | 数值 |
|----|------|
| per-step \(\Delta e\) median / p95 | 0.31% / 0.36% |
| per-step \(\Delta K\) median | 0.55% |
| Taylor K err @ 该量级 | ≈ 0.06% |
| ep1→ep100 大跳 Taylor err | ≈ **613%**（不可用） |

Taylor sweep（相对 K 误差随 \(\Delta e\) 增大）：

| scale | taylor_k_rel_err_mean |
|-------|----------------------|
| 0.01 | 0.0006 |
| 0.05 | 0.016 |
| 0.2 | 0.23 |
| 1.0 | 2.33 |

### 5.4 推理侧 stale / Taylor / rebuild（drift_sweep）

在 itemkv-alllayers ckpt 上，按 scale 缩放 emb delta：

| \(\|\Delta e\|/\|e\|\) | 现象 |
|------------------------|------|
| ~0.1%–1% | stale / taylor / rebuild 的 HR@10 **几乎贴死** |
| ~2%–5% | taylor 贴近 rebuild；与 stale 略分叉 |
| ≥8% | 指标整体掉；taylor≈rebuild，但相对 exact 的绝对收益有限 |

结论：真实 **step 级小漂移** 下，stale 已很强；Taylor 的下游增益有限，更适合作为「KV 误差 vs \(\|\Delta e\|\)」的分析工具。

---

## 6. 方案总览图

```
                    ┌─────────────────────────────────────┐
                    │         Vanilla HSTU                │
                    │  x=e+P → 同一 x 投 Q,K,V,U + RAB   │
                    │  中间 emb 更新 → 需（后缀）重算      │
                    └─────────────────────────────────────┘
                                      │
                    架构约束：K,V ← content only
                                      ▼
         ┌────────────────────────────┴────────────────────────────┐
         │                                                         │
         ▼                                                         ▼
┌─────────────────────┐                               ┌─────────────────────┐
│  L0-only itemkv     │  ← 推荐主方案                  │  all-layers itemkv  │  ← 消融
│  L0 表 Exact        │                               │  全层表 Exact       │
│  深层标准 HSTU      │                               │  深层语义更偏 memory│
└─────────┬───────────┘                               └─────────────────────┘
          │
          │  emb 更新后深层怎么办
          ▼
┌──────────────────────────────────────────────────────────────┐
│  L0: rebuild / Taylor(脏 item 行)                            │
│  L1+: stale | near_window | selective_r | full recompute     │
│  画质量–代价 Pareto                                          │
└──────────────────────────────────────────────────────────────┘
```

---

## 7. 关键代码与资产索引

| 主题 | 路径 |
|------|------|
| 生产 HSTU / STU + 序列 append cache | `modules/stu.py`, `modules/hstu_transducer.py`, `modules/dlrm_hstu.py` |
| Research HSTU / RAB | `research/modeling/sequential/hstu.py` |
| 加性位置+时间（生产） | `ops/pytorch/pt_position.py`, `modules/positional_encoder.py` |
| Content-KV / RoPE（实验） | `cxl0:.../rope.py`, `cxl0:.../hstu.py` `_compute_uvqk` |
| 全局表 / RcLLM infer | `cxl0:.../global_item_kv.py` |
| Selective recompute | `cxl0:.../selective_recompute.py` |
| Taylor | stash / `taylor_item_kv.py`, `scripts/kv_cache/compare_rcllm_taylor_inference.py` |
| 配置 | `cxl0:configs/ml-1m/hstu-{itemkv,ropekv,deltakv,strongbias,rcllm-alllayers}-final.gin` |
| 结果 | `results/kv_cache_pipeline/`, `results/itemkv_ab/`, `results/rcllm_recompute_sweep/`, `results/rcllm_taylor_ab/`, `results/emb_kv_drift/` |

说明：多数 research inference 文件 **不在当前 `main` 工作区**，在 `cxl0` / stash；用 `git show cxl0:<path>` 查看。

---

## 8. 结论（当前共识）

1. **Vanilla HSTU 无法对中间 emb 更新做 O(1) 的最终 item-KV 补丁**；strict latest-view 的精确基线仍是从最早脏位置重算后缀。  
2. **Layer-0 UVQK 投影贡献可精确分解**：embedding 更新只需重建 hot item 的 content/projection row；这是模型数学不变的计算重排。  
3. 默认生产方案是 **dense epoch fencing + live candidate + bounded-stale user KV + pull-based lazy exact suffix rebase**，避免热门 item 向全部用户 fan-out。  
4. **Content-KV 是第二阶段架构变更**：L0-only 掉点较小；all-layers 语义偏离 self-attn，掉点更大。  
5. **时间**在 vanilla 路径继续按 additive time bucket 精确合成；content-KV 路径应继续走 RAB/RoPE，不应被删除。  
6. **Taylor** 降级为 drift 分析和阈值工具，主路径使用直接 row rebuild 与 suffix replay。  
7. 深层预算仍不足时，才评估 near/selective、window 或 frozen cache encoder 等新架构。

---

## 9. 未来方向

### 9.1 主线（建议优先）

1. **先验证零模型改动：Exact Layer-0 Factorized Projection Cache**  
   - FP32/BF16 比较 U/V/Q/K、attention output 和最终 user embedding  
   - hot item 仅缓存 `content + projected row`；实测 HBM/DRAM 命中率和 memory-bound 风险  

2. **生产一致性：dense epoch + bounded stale + lazy suffix rebase**  
   - sparse WAL 按 item 合并，candidate 始终读取 live embedding  
   - 用户请求时定位最早脏 occurrence；不做 item→user eager invalidation  
   - 扫描 TTL、版本差、累计 drift 与 replay admission budget  

3. **评测协议：中间 item emb 更新**（现有实验偏 append / 全局 scale delta）  
   - 随机改中间 \(k\) 个位置 / 按流行度改热门 item / 滑窗模拟在线微调  
   - 指标：HR/NDCG、用户向量 MSE、KV MSE、相对 full 的 FLOPs / 延迟  

4. **只有 replay 超预算时才 A/B L0-only content-KV**  
   - 重训并报告相对 vanilla 的稳定 gap  
   - L0 全局表 parity：gather ≡ full（同架构）必须 Δ=0

### 9.2 架构打磨

4. **位置后置纯化**：比较 itemkv（P 进 Q）vs rope vs「纯 content QKV + 强 RAB」  
5. **Action / context**：按 §3.4 拆支路，验证复合键或 side→Q-only 仍 Exact  
6. **Production 路径**：若要对齐 `DlrmHSTU`，需处理加性 time emb 与 contextual 前缀（优先 RoPE/RAB，避免 reverse-pos 进 content）

### 9.3 近似与系统（次优先）

7. **Taylor**：仅保留为误差诊断，不作为 serving 主更新路径  
8. **漂移阈值**：\(\|\Delta e\|<\tau\) 允许 bounded stale；超限触发 lazy exact rebase  
9. **系统**：全局 item row 原子发布；per-user cache 使用 watermark/Bloom summary 拉取检测，禁止全局扫写  

### 9.4 不建议作为主 claim

- 宣称「未改 HSTU，仅加 cache」  
- 以 all-layers itemkv 作为默认最优架构  
- 以大 checkpoint 跳变上的 Taylor 作为系统卖点  

---

## 10. 一页纸叙事（对外）

> 我们首先保持 vanilla HSTU 不变，把 Layer-0 的 `LayerNorm → UVQK` 精确重排为 item、位置、时间和 action 的投影贡献合成，使热门 item embedding 更新只需重建一次全局 projection row。用户 KV 按 dense epoch 和 sparse watermark 管理：candidate 始终使用 live embedding，历史在明确的 stale bound 内复用，超限后于下一次请求从最早脏位置做精确 suffix replay。该路径不声称 stale 窗口内 fully-latest exact，但 rebase 后恢复 vanilla 结果；只有 replay 预算不达标时，才升级到需重训的 L0-only content-KV。

---

*本文档为研究备忘，数字来自仓库内已有 `results/`；复现请对照 `cxl0` 配置与对应 slurm/脚本。*
