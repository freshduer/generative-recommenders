# HSTU Embedding–KV 联动更新设计

> 日期：2026-07-20  
> 目标：在 item embedding 高频在线更新、10% item 承担约 90% 访问的条件下，给出可解释、可验证、可生产化的 HSTU KV cache 一致性方案。  
> 约束：HSTU dense 参数低频更新；item embedding 行高频更新；允许秒/分钟级有界陈旧，最终迁移到最新 embedding snapshot。

## 1. 执行摘要

推荐默认采用：

> **Dense-Epoch Pinned Vanilla HSTU + Exact Layer-0 Factorized Projection Cache + Bounded-Stale User KV + Lazy Exact Suffix Rebase**

核心不是给旧 KV 做 Taylor 补丁，而是把问题分成三个不同层次：

1. **全局 item 热更新**：embedding 更新后，精确重建该 item 的 content MLP 输出和 Layer-0 UVQK 投影贡献行；更新一次，供所有请求复用。
2. **在线请求的 freshness**：candidate/item scoring 始终读取 live embedding；历史 user KV 在明确的 TTL、版本差或累计 drift 范围内复用。
3. **深层一致性恢复**：超过 stale bound 后，不向所有用户推送 invalidation，而是在用户下一次访问时合并多次 item 更新，从最早脏位置执行 vanilla HSTU suffix replay。

正确性必须分三种口径：

- Layer-0 投影贡献合成：在实数数学下与当前 vanilla HSTU **严格等价**，不改训练目标和注意力结构。
- stale 窗口内的历史 KV：相对“所有历史立即使用最新 embedding”的模型是**有界近似**。
- lazy rebase 完成后：在固定 dense epoch 下恢复 vanilla latest-snapshot 的**精确结果**。

如果业务要求每次 embedding 更新后所有历史 occurrence 立即变成 latest-view，则不存在低成本通用补丁；唯一严格方案仍是从最早脏位置重算后缀。

---

## 2. 当前实现与失效原因

生产数据流为：

```text
item id
  → EmbeddingCollection
  → ContextualPreprocessor
      content MLP
      + action MLP
      + additional-feature MLP
  → HSTUPositionalEncoder
      × √D
      + reverse position embedding
      + query-relative time-bucket embedding
  → 每层 STU
      LayerNorm → UVQK projection → attention → gate/output/residual
```

关键实现：

- item 与 user 路径：`generative_recommenders/modules/dlrm_hstu.py`
- additive content/action/context：`generative_recommenders/modules/preprocessors.py`
- additive position/time：`generative_recommenders/modules/positional_encoder.py`、`ops/pytorch/pt_position.py`
- UVQK 与 cache：`generative_recommenders/modules/stu.py`、`ops/hstu_compute.py`
- HSTU attention：`generative_recommenders/ops/pytorch/pt_hstu_attention.py`

生产 cache 是 **per-layer、per-user、append-only** 的 jagged K/V cache，不是 item 级 cache。其成立条件是历史输入保持不变。

设第 \(j\) 个历史 token 的 embedding 更新。Layer-0 的 \(K_j,V_j,Q_j,U_j\) 直接改变。对任意 \(t\ge j\)，因果 attention 都可能读取 \(K_j,V_j\)，所以 Layer-0 输出 \(h_t^1\) 改变。下一层输入因此在整个后缀上改变，深层 Q/K/V/U 继续级联失效。

污染集合可写成：

\[
D_0=\{j\},\qquad
D_{\ell+1}=\{t:\exists s\in D_\ell,\ s\le t\}.
\]

对 dense causal attention，一层后即有：

\[
D_1=\{j,j+1,\ldots,N\}.
\]

因此：

- 当前最终 K/V 不能以单一 `item_id → KV` 精确表示，因为它还依赖 position、time、action 和用户上下文。
- 即便 Layer-0 的某个 item K/V 被精确替换，Layer-1+ 的历史状态仍然 stale。
- checkpoint 能复用未污染前缀，但不能消除后缀依赖锥。

---

## 3. 为什么不使用一阶 Taylor

对

\[
f(e)=\operatorname{UVQK}\!\left(
\operatorname{LN}(c(e)+p+t+a+\cdots)
\right),
\]

一阶近似为：

\[
f(e+\Delta e)\approx f(e)+J_f(e)\Delta e.
\]

它不适合作为主更新路径：

1. LayerNorm 的均值、方差和缩放带来明显曲率；SiLU 又引入二阶项。
2. attention 中存在 \(\Delta q^\top\Delta k\)、\(\Delta a\,\Delta v\) 等一阶展开遗漏的交叉项。
3. 热 item 在一次物化前通常累计多次更新，展开点快速过期。
4. 完整 Jacobian 存储昂贵，JVP 成本常接近一次 forward；对单行 content/projection，直接 rebuild 更便宜。
5. 深层误差经过 Jacobian 乘积传播，局部数值误差不等于最终 ranking 误差。
6. top-K 排名对接近的 score 不连续，小误差也可能交换候选次序。

仓库已有结果同样表明：step 级小漂移时 Taylor 数值误差小，但 stale 已很强；checkpoint 大跳时误差会崩溃。因此 Taylor 适合做 drift 度量和阈值分析，不适合成为一致性协议。

---

## 4. Exact Layer-0 Factorized Projection Cache

### 4.1 精确分解

生产 Layer-0 的输入可写为：

\[
x=\alpha c_{\rm item}
  +\alpha a_{\rm action}
  +\alpha z_{\rm additional}
  +p_{\rm pos}
  +t_{\rm time},
\qquad \alpha=\sqrt D.
\]

令这些加性分支统一为 \(x=\sum_r z_r\)。LayerNorm 定义为：

\[
\operatorname{LN}_{\gamma,\beta}(x)
=
\frac{x-\mu(x)\mathbf 1}{s(x)}\odot\gamma+\beta,
\quad
s(x)=\sqrt{\operatorname{var}(x)+\epsilon}.
\]

当前 UVQK pre-activation 为：

\[
q_{\rm all}=\operatorname{LN}_{\gamma,\beta}(x)W+b.
\]

定义：

\[
P_r=(z_r\odot\gamma)W,\qquad
g=\gamma W,\qquad
h=\beta W+b.
\]

则：

\[
\boxed{
q_{\rm all}
=
\frac{\sum_r P_r-\mu(x)g}{s(x)}+h
}
\]

这只是对 LayerNorm 后线性层的代数重排。在相同 \(\mu\)、biased variance、\(\epsilon\)、\(\gamma,\beta,W,b\) 下，与当前模型数学严格等价。

随后保持当前顺序：

```text
q_all
  → split [U_raw, V, Q, K]
  → SiLU(U_raw)
  → 原 HSTU attention/output
```

只有 U 应用 SiLU；V/Q/K 不应用该激活。projection bias 只能在 \(h\) 中加入一次。

### 4.2 它缓存什么

对 item \(i\) 缓存：

\[
c_i=\operatorname{ContentMLP}(E[i]),
\]

\[
P_{{\rm item},i}
=
\left((\alpha c_i)\odot\gamma\right)W.
\]

embedding 行更新时：

```text
E_old[i] → E_new[i]
  → rebuild c_i
  → rebuild P_item,i
  → atomic publish bundle
```

必须同时保留 \(c_i\)，因为在线仍需重建原始 \(x\) 来计算 \(\mu(x)\) 和 \(\operatorname{var}(x)\)。只存 \(P_i\) 无法恢复方差中的分支交叉项。

其他分支：

- position：可缓存 `P_pos[position_bucket]`，但 bucket 必须按 target-aware reverse position 在线选择。
- time：可缓存 `P_time[time_bucket]`，但 bucket 依赖当前 query time，必须在线计算。
- action：可按实际 action state 缓存；不能假设只由 item id 决定。
- additional features：联合 MLP 是非线性的，cache key 必须是完整 feature tuple。
- contextual prefix：是 per-user 独立 token，不能进入全局 item 表。

### 4.3 数值等价边界

实数算术下公式严格成立；浮点实现不保证 bitwise parity：

- 当前 LayerNorm 通常以 FP32 计算，随后 cast 回 BF16/FP16 再做 GEMM。
- 新路径先离线做分支 GEMM，再在线求和、缩放，改变了舍入和累加顺序。
- TF32/BF16 GEMM 和多个 projection row 的求和不满足结合律。

验收应使用：

- FP32：严格小容差；
- BF16/FP16：按 U/V/Q/K、attention output 和最终 user embedding 分层设置容差；
- ranking：额外验证 top-K flip rate。

方差必须采用与基线一致的 centered two-pass 和 `correction=0`，不能用容易 cancellation 的 \(E[x^2]-E[x]^2\)。

该路径仅用于 eval/inference。训练态 input dropout 会破坏固定分支投影的直接复用。

### 4.4 成本

若 \(D=512\)，UVQK 总维度 \(M=2048\)：

- 原始 Layer-0 UVQK：约 \(D\times M=1{,}048{,}576\) FMA/token。
- 分解路径：原始分支重建和统计为 \(O(D)\)，projection contribution 合成为 \(O(RM)\)。
- BF16 下每个 hot item 的 `P_item + c_item` 约为 \(4\,\mathrm{KiB}+1\,\mathrm{KiB}=5\,\mathrm{KiB}\)。

全量十亿 item 存 projection row 不现实，因此应采用：

- hot item：HBM/本地 DRAM 复制；
- warm item：分片 DRAM；
- cold item：只存 embedding/content，首次访问 lazy materialize；
- 以访问收益和 row 大小决定复制阈值，而不是硬编码 top 10%。

该优化会从 compute-bound 转向 memory-bound，真实收益必须用批量大小、命中率和 HBM 带宽实测，不能直接用 FLOP 比例推断。

### 4.5 它不能解决什么

Factorized Projection Cache：

- 能精确降低 Layer-0 UVQK 生成成本；
- 能让 item embedding 更新只重建一次全局 projection row；
- 不能得到 position/time 无关的最终 item K/V；
- 不能跳过 Layer-0 attention 的 suffix recompute；
- 不能使 Layer-1+ hidden 或 K/V 变成 item-independent。

因此它是 **零模型改动的计算优化**，不是深层 cache 失效的完整答案。

---

## 5. 默认生产架构

### 5.1 两个版本时钟

维护两个独立版本：

- `dense_epoch`：HSTU dense 权重、content/action/additional MLP、LayerNorm、position/time 表和 feature schema 的一致性版本。
- `sparse_version`：每个 item embedding 行的单调版本。

一个可服务快照为：

\[
\mathcal V=
(
v_{\rm dense},
v_{\rm sparse\ watermark},
v_{\rm feature\ schema}
).
\]

规则：

1. 一个 `dense_epoch` 内 \(\gamma,\beta,W\) 等 dense 参数固定。
2. sparse item rows 可以持续更新。
3. dense 参数切换时创建新 cache namespace，使用蓝绿发布；旧 user cache 不跨 dense epoch 复用。
4. candidate 与历史路径不能悄悄混用未知版本；混合是显式 bounded-stale contract，而不是偶发状态。

### 5.2 全局 row bundle

每个 hot item 发布一个不可分割 bundle：

```text
RowBundle {
  dense_epoch
  item_id
  sparse_version
  embedding
  content_mlp_output
  projected_uvqk_contribution
  checksum
}
```

在线 trainer 输出 WAL：

```text
(item_id, old_version, new_version, embedding_delta/full_row,
 optimizer_step, checksum)
```

builder 执行：

1. 按 item 合并同一发布窗口内的多次更新；
2. 写入新 embedding 行；
3. 精确执行 content MLP；
4. 精确重建 Layer-0 projected row；
5. 校验 checksum；
6. 用 CAS/RCU 原子切换 bundle 指针；
7. 在引用计数和 grace period 满足后回收旧行。

任何请求只能看到同一 bundle 内的 embedding/content/projection，不能看到 `E^v` 配 `P^{v-1}`。

### 5.3 per-user cache metadata

每个 user cache 保存：

```text
UserKV {
  dense_epoch
  sparse_watermark
  sequence_ids
  sequence_versions
  block_item_summary
  per_layer_kv
  last_rebase_time
}
```

`block_item_summary` 可用 sorted item ids、compact hash 或 Bloom filter 快速排除无关更新；Bloom 命中后仍必须精确比较 item/version，不能用概率结构决定 correctness。

### 5.4 bounded-stale 判定

历史 KV 可继续复用，直到任一条件触发：

\[
\text{age}>\tau_{\rm ttl},
\]

\[
\max_i(v_i^{\rm live}-v_i^{\rm cache})>\tau_{\rm version},
\]

\[
\sum_{i\in history}
w_i\frac{\|E_i^{\rm live}-E_i^{\rm cache}\|}
{\|E_i^{\rm cache}\|+\epsilon}
>\tau_{\rm drift}.
\]

\(w_i\) 可结合 occurrence recency、历史 attention mass 和 item 业务重要度。阈值用于决定何时 rebase，不用于 Taylor 修正。

请求路径：

```mermaid
flowchart LR
  Req[Request] --> Read[Read user KV metadata]
  Read --> Epoch{dense epoch match?}
  Epoch -->|No| Full[Rebuild in new namespace]
  Epoch -->|Yes| Dirty[Compare WAL watermark and item versions]
  Dirty --> Fresh{Within stale bound?}
  Fresh -->|Yes| Serve[Reuse history KV; score candidate with live embedding]
  Fresh -->|No| Rebase[Lazy exact suffix rebase]
  Rebase --> Swap[Atomic cache swap]
  Swap --> Serve
```

### 5.5 live candidate

candidate/item scoring 总是使用 live embedding。这样 freshness 最直接影响的路径不等待 user history rebase。

需要明确：在 stale 窗口内，live candidate 与 epoch-pinned history 是混合 snapshot。它是设计好的有界一致性，不是 fully-latest exact。训练与离线评估应模拟该 serving contract，避免 train/serve skew。

### 5.6 lazy exact suffix rebase

当 stale bound 超限：

1. 从 user watermark 之后的 WAL 中取出 touched item 集合；
2. 按 item id 合并多次更新，只保留目标 snapshot 的最终版本；
3. 用 block summary 定位候选脏块；
4. 精确比较 sequence item/version，找到最早脏位置 \(j_*\)；
5. 保留 \(j_*\) 前所有层的有效 prefix KV；
6. 用目标 sparse snapshot 重建 \([j_*,N]\) 的输入；
7. 对每层执行 suffix query 对完整 prefix+suffix K/V 的 vanilla attention；
8. 生成新 user cache，原子切换 watermark。

若后缀长度 \(m=N-j_*+1\)，dense causal attention 的 replay 复杂度近似：

\[
C_{\rm replay}
=\Theta(L_{\rm layer}\,mN\,d_{\rm attn})
+\Theta(L_{\rm layer}\,mD^2).
\]

Factorized Projection Cache 可以降低 Layer-0 projection 部分，但不能消除 attention 和深层 replay。

### 5.7 防止热点击穿

10/90 分布下，热门 item 更新会影响几乎所有 user history。禁止维护 `item → 全部 user cache` 的 eager invalidation fan-out。

采用：

- **update coalescing**：一个发布窗口内每个 item 只物化最终版本；
- **pull-based detection**：用户请求时检查版本，不主动扫所有用户；
- **single-flight**：同一 user 同一目标 snapshot 只允许一个 rebase；
- **admission control**：按 replay FLOPs、GPU queue、P99 预算控制并发；
- **stale-while-revalidate**：业务允许时先返回 bounded-stale 结果，后台完成 rebase；
- **hot row replication**：只复制全局 item bundle，不复制到所有 user cache；
- **priority**：高 drift、高价值或高活跃用户优先 rebase。

多次热门更新因此被压缩成“每个活跃用户在一个 stale 窗口内至多一次 rebase”，而不是“每次 item 更新乘以受影响用户数”。

---

## 6. Dense checkpoint 切换

dense 参数更新会改变所有层的 projection 和 hidden state，无法沿用旧 user KV。

发布协议：

1. 在 `dense_epoch = e+1` 下构建 position/time projection 表和 hot item projection rows；
2. shadow 流量执行 full/rebase parity 与质量验证；
3. 原子切换 active epoch；
4. 新请求优先在新 namespace 建 cache；
5. 旧 epoch 在 TTL 内用于 in-flight/stale-while-revalidate；
6. 达到覆盖率后 GC 旧 namespace。

不得直接把新 dense 权重与旧 KV 混用。PrefillShare、ICaRus、DroidSpeak 等跨模型 cache 复用技术需要额外训练或选择性重算，不提供 vanilla 的普遍精确映射。

---

## 7. 何时需要改模型架构

### 7.1 第二阶段：L0-only Content-KV

只有当 lazy replay 的 P99 或 FLOPs 持续超预算时，再评估：

\[
K_i^0=K_c(E[i]),\qquad V_i^0=V_c(E[i]),
\]

\[
Q_i^0,U_i^0=f(x_i,\mathrm{position},\mathrm{time},\mathrm{action}).
\]

位置可通过 RoPE，时间继续通过 RAB 注入。此时最终 Layer-0 K/V 才能成为全局 item 表，embedding 更新后直接 rebuild 一行。

代价：

- 改变 vanilla Q/K/V 生成规则；
- 需要重训和 A/B；
- Layer-1+ 仍是标准 self-attention，深层 stale 仍需处理；
- 当前实验表明 L0-only gap 较小，但不是零。

### 7.2 第三阶段：彻底消除级联

若业务目标是让最新 item memory 立即生效、且完全避免历史 hidden 更新，则必须改变依赖图，例如：

- frozen logical cache encoder + cache-conditioned fresh decoder；
- BAT 式 user/item bipartite attention；
- all-layer item memory / query-only decoder；
- GEMs 式 recent、mid-term、lifecycle 多时间尺度记忆；
- 窗口 attention + 稳定长期摘要。

这些结构可以对各自定义的新模型精确执行，但不能宣称与 vanilla latest-view HSTU 数学等价。

---

## 8. 验证计划与上线门槛

### 8.1 数值 parity

对原路径和 factorized path 比较：

- Layer-0 `U_raw/U/V/Q/K`；
- Layer-0 attention output；
- 多层最终 user embedding；
- candidate score；
- top-K flip rate。

覆盖：

- FP32、BF16；
- 不同 sequence length；
- position/time bucket 边界；
- action/additional feature 组合；
- contextual prefix；
- append cache 与 suffix replay。

### 8.2 系统性能

测量：

- projection row build throughput；
- HBM/DRAM row cache 命中率；
- Layer-0 GEMM 时间节省；
- 新 combine kernel 的带宽瓶颈；
- replay 后缀长度分布；
- rebase FLOPs、P50/P95/P99；
- single-flight 合并率；
- dense epoch warming 与 GC 成本。

负载必须包含：

- 10% item 承担 90% 访问；
- hot item 更新率与访问率正相关；
- 多次更新在一个 watermark 窗口内合并；
- burst 更新和 dense checkpoint 切换。

### 8.3 质量

同时采样三条路径：

1. fully-latest full recompute oracle；
2. 正式 bounded-stale + lazy rebase；
3. 完全 stale 下界。

比较：

- HR/NDCG/NE；
- user representation MSE/cosine；
- score KL 与 top-K overlap；
- 不同 TTL、version gap、drift threshold 的 Pareto 曲线；
- 热 item、长序列、高活跃用户分桶。

### 8.4 决策门槛

建议顺序：

1. **先证明** factorized projection 数值与速度收益；
2. **再上线** 零模型改动的 epoch fencing、bounded stale 和 lazy exact replay；
3. 只有 replay 预算无法满足且质量允许时，才进入 content-KV 或双流架构 A/B。

---

## 9. Fused kernel 改造边界

当前融合路径：

```text
x
  → weighted LayerNorm
  → normalized_x
  → addmm(normalized_x, W, b)
  → split U/V/Q/K
  → SiLU(U)
  → attention
```

候选 Layer-0 路径：

```text
branch raw-vector gather + x reconstruction
  → stats-only LayerNorm kernel: mean, rstd
  → projected-contribution gather/combine
  → split U/V/Q/K
  → SiLU(U)
  → unchanged attention/output kernel
```

combine：

\[
z_m=\left(\sum_rP_{r,m}-\mu g_m\right)\operatorname{rstd}+h_m.
\]

要求：

- mean/rstd 使用 FP32；
- split layout 与现有 kernel 完全一致；
- prefill、`cached_forward` 和 suffix replay 使用同一合成逻辑；
- 保留旧 GEMM path 作为 parity fallback；
- dense epoch 变化自动失效全部 projection rows。

---

## 10. 外部研究依据

- HSTU：Zhai et al., [Actions Speak Louder than Words](https://arxiv.org/abs/2402.17152)
- 推荐 embedding 增量发布：ByteDance, [Monolith](https://arxiv.org/abs/2209.07663)
- 低延迟模型更新：[Ekko](https://www.usenix.org/conference/osdi22/presentation/sima)
- 在线推荐模型更新：[QuickUpdate](https://www.usenix.org/conference/nsdi24/presentation/matam)
- 跨微调模型选择性 KV 复用：[DroidSpeak](https://www.usenix.org/conference/nsdi26/presentation/liu-yuhan)
- 非前缀选择性重算：[CacheBlend](https://arxiv.org/abs/2405.16444)
- 位置独立缓存：[EPIC](https://proceedings.mlr.press/v267/hu25j.html)
- 推荐二部注意力：[BAT](https://doi.org/10.1145/3779212.3790131)
- 冻结 cache encoder：[PrefillShare](https://arxiv.org/abs/2602.12029)、[ICaRus](https://arxiv.org/abs/2603.13281)
- 多时间尺度推荐记忆：[GEMs](https://arxiv.org/abs/2602.13631)
- 动态 attention 的算法与条件下界：[Algorithm and Hardness for Dynamic Attention Maintenance](https://proceedings.mlr.press/v235/van-den-brand24a.html)

---

## 11. 最终结论

1. 当前 HSTU 的最终 item K/V 不能被单独精确复用；位置、时间、侧特征和深层上下文都参与其生成。
2. 不必立刻改变模型：Layer-0 的 UVQK **投影贡献**可以精确因式分解并按 item 复用，这是计算重排，不是 content-KV。
3. 热 item 更新只应重建一次全局 row bundle，不能向全部 user cache eager fan-out。
4. 深层失效用 `dense_epoch + bounded stale + pull-based lazy exact suffix rebase` 管理；这是当前约束下模型风险最低的默认方案。
5. Taylor 不作为主更新路径。
6. 只有当真实 replay Pareto 不达标时，才用 L0-only content-KV；只有必须彻底取消级联时，才进入 frozen encoder、二部注意力或多流记忆等新架构。

