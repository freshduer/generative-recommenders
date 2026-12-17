# GRUpdate 论文写作与实验计划

## 1. 论文只讲一条主线

> 在线更新能够提升生成式推荐的质量，但会使 HSTU 的历史 KV Cache 失效。Embedding 更新和 Dense 更新造成的失效方式不同，因此 GRUpdate 分别使用 AngularAdapter 和 QoS-aware 双模型迁移，在保持模型新鲜度的同时控制请求尾延迟。

全文所有章节、图和实验都应该服务这条主线。

MLSys 2027 Research Track 主文最多 **10 页（不含参考文献）**，因此主文只保留能够直接证明核心贡献的实验。完整消融、更多更新周期、更多负载点和多节点扩展放到独立附录。官方要求见 [MLSys 2027 Call for Research Papers](https://mlsys.org/Conferences/2027/CallForResearchPapers)。

---

## 2. 推荐的论文结构

### Abstract

用 5 句话完成：

1. HSTU 使用 KV Cache 加速长序列推荐。
2. 在线更新 embedding 和 dense 参数会使缓存失效。
3. AngularAdapter 处理 embedding 更新造成的表示陈旧。
4. 双模型渐进迁移处理 dense 更新造成的全局缓存失效。
5. 给出最重要的质量、P99、吞吐和额外内存数字。

Abstract 最后写，目前可以保留实验数字占位符。

### 1. Introduction

建议写 5 段：

1. **背景**：生成式推荐模型越来越大，用户序列越来越长，因此依赖 KV Cache。
2. **需求**：用户兴趣和物品热度变化很快，embedding 需要秒级更新，dense 模型需要小时级更新。
3. **挑战**：embedding 更新造成部分缓存陈旧；dense 更新使全部缓存与模型版本不兼容。
4. **方法**：GRUpdate 使用 AngularAdapter 和双模型迁移分别解决两个问题。
5. **贡献**：系统分析、两项技术、端到端实验。

Introduction 中必须提前给出 3–4 个最终实验数字。

### 2. Background

#### 2.1 HSTU Serving 与 KV Cache

解释：

- 用户历史如何进入 HSTU；
- 每层 K/V 如何产生；
- 新行为如何 append；
- full prefill 为什么比 KV append 贵。

#### 2.2 Streaming Model Update

解释两个更新时钟：

- sparse embedding：秒级或分钟级；
- dense 参数：小时级。

#### 2.3 状态和版本定义

定义：

- dense 模型版本 `θ_e`；
- embedding 版本 `E_t`；
- KV Cache 版本；
- Adapter 版本 `A_e`。

核心不变量：

> Blue 路径只能使用 `(θ_e, A_e, KV_e)`，Green 路径只能使用 `(θ_{e+1}, A_{e+1}, KV_{e+1})`。禁止新 dense 配旧 KV，也禁止新 Adapter 修正旧 dense 的表示。

### 3. Motivation

这一节只展示问题和观察，不详细介绍方法。

#### 3.1 在线更新确实提升质量

比较：

- 全部冻结；
- 只更新 embedding；
- embedding streaming + dense 每 1 小时更新；
- embedding streaming + dense 每 4 小时更新。

使用绝对 NDCG@10 和置信区间。不得人工改变曲线。

#### 3.2 Embedding 更新产生质量—延迟矛盾

依次证明：

1. embedding 变化越大，user vector 偏转越明显；
2. user vector 偏转越大，真实 next-item NDCG 越低；
3. 频繁重算 KV 能恢复质量，但 full prefill 延迟很高。

#### 3.3 Dense 更新造成全局延迟尖峰

展示：

- dense publish 后 KV 全部失效；
- full-prefill 请求比例和 P99 突然升高；
- 最近活跃的一小部分用户贡献下一小时的大部分请求。

本节最后总结三个设计目标：

1. Sparse 更新不能频繁重算全部 KV。
2. Dense 更新不能阻塞在线请求。
3. 所有模型、Adapter 和 KV 必须版本一致。

### 4. GRUpdate Design

#### 4.1 系统总览

按一次请求的执行过程讲：

1. 请求到达；
2. 根据用户 KV 版本选择 Blue 或 Green；
3. 使用对应 epoch 的 Adapter 修正 sparse staleness；
4. drift 过大时触发精确 KV 重算；
5. 使用当前 item table 计算推荐结果。

#### 4.2 AngularAdapter

按照以下顺序写：

1. **保存的状态**：stale user vector、历史 item ID、embedding birth version、position、recency。
2. **Delta 获取**：`Δe_t = e_now[t] - e_birth[t]`，说明 `e_birth` 的存储和回收方式。
3. **Top-K 选择**：根据 embedding magnitude 和 recency 选 token。
4. **模型结构**：stale user 是 Query，top-K delta 是 Key/Value，预测 user-vector correction。
5. **切空间修正**：将 correction 投影到单位球切空间。
6. **Monitor/Fallback**：KV 太旧、累计 drift 太大或预测不可靠时执行 exact rebuild。
7. **训练方法**：Sparse oracle 必须保持相同 dense `θ_e`，只使用最新 embedding 重新计算。

复杂度必须诚实写为：

> Delta lookup 和 top-K selection 可能需要 `O(Ld)`，Adapter 网络本身为 `O(Kd)`。

还要说明 AngularAdapter 只修正最终 user vector，并不直接修复中间层 KV，所以必须用 fallback 控制跨请求误差累积。

#### 4.3 QoS-aware Dense Migration（CPU Green-KV rebuild）

按 publish 时间线写：

1. 同时保留 Blue `(θ_e, A_e, KV_e)` 和 Green `(θ_{e+1}, A_{e+1}, KV_{e+1})`。
2. Green KV **整段重算在 host CPU 上完成**。GPU serve stream 从不发 Green prefill，也不 `wait` copy stream。
3. 先重建 Queue A（当前 GPU 常驻、占 HBM 的高价值用户），再重建 Queue B（host 层）。copy ring 反压时 worker 改算 Queue B，CPU 保持 work-conserving。
4. CPU 算完后把 KV 按页写入 NUMA 本地 pinned ring，再按 1–4 MB 分块、按 PCIe switch 限速 H2D 到新分配的 Green pages。`Event.query()` 之后只是入队；**block-table flip 发生在 serving iteration 边界**。
5. 重建快照长度记为 `L0`。flip 之后多出来的行为走普通 Green append（catch-up），不额外引入 GPU prefill。
6. Blue 流量降到阈值或到达 `T_max` 后退役 Blue 权重。仍未迁移的用户在自己的请求路径上走 GPU prefill（miss），这一部分单独统计。
7. Green KV 标记 `(θ_{e+1}, E_snapshot, A_{e+1})`，每个 token 保留 embedding birth version。

用户优先级：

```text
value(u) = E[requests of u before Blue retire] × dQ(u)
cost(u)  = measured_cpu_ms(L_u)
score(u) = value(u) / cost(u)
```

每个 socket 一个 AIMD 控制器，直接观察 **host 侧窗口 P99**、serving 线程 CPU 利用率和 PCIe H2D 字节数，输出活跃 worker 数和 copy 速率。不使用平均延迟 EWMA。

CPU kernel 写进 Implementation：bf16 oneDNN GEMM、融合 flash 式 HSTU attention（向量化 SiLU、因果/窗口块跳过）、最后一层只算 K/V、jagged 批处理、直写页布局。论文假设 host 侧有 embedding 镜像，流式更新时与 GPU 表同时写入。

### 5. Implementation

写清楚实际实现，而不是重复算法：

- 修改了哪些 HSTU serving 组件（paged KV、block table、CPU rebuild worker）；
- embedding birth version 和 host embedding 镜像存在哪里；
- Blue/Green KV 如何按页编号、在 iteration 边界 flip、按 epoch 回收；
- continuous batching 如何实现；serve stream 为何从不 wait copy stream；
- CPU kernel（融合 HSTU attention、最后一层 K/V、bf16 GEMM）和 NUMA / RDT / SCHED_IDLE 隔离；
- 控制器多久根据窗口 P99 更新 worker 数和 PCIe 预算；
- 8 卡 node：每 socket 一个 worker 池服务本地 GPU，用户一致性哈希分片；
- Adapter checkpoint 如何与 dense epoch 配对。

报告以下开销：

- Adapter 参数量和 checkpoint 大小；
- delta lookup、top-K、Adapter 各自延迟；
- 每个历史 token 的额外元数据；
- 第二份 dense 权重；
- Blue/Green KV 峰值 HBM；
- controller CPU 开销和发布网络带宽。

### 6. Evaluation

MLSys 27 主文做 **5 组紧凑实验**：

1. Full GRUpdate 端到端结果；
2. AngularAdapter 的质量—开销结果；
3. Dense migration 的 P99—迁移速度结果；
4. SLO-compliant throughput 与 scaling；
5. 三个关键参数的 sensitivity。

每组只使用一个三 panel figure。完整消融、更多更新周期、burst、HBM budget 和 predictor sensitivity 放附录。

#### 6.1 Experimental Setup

Table 1 只放：

- 三个数据集及时间切分；
- HSTU 模型配置；
- 实际测试硬件（2×RTX 4090 + Xeon 6438Y+；8 卡为校准模拟器外推）；
- sparse/dense 更新周期；
- P99 SLO；
- baseline 定义。

质量和 workload-dependent 系统实验都在 KuaiRand-27K、KuaiRec、RecFlow 上完成。只有与数据分布无关的 kernel/序列长度 microbenchmark 使用一套共同模型配置，不需要按数据集重复。

#### 6.2 Baseline：主文到底和谁比较

主文不要放十几个 baseline，只保留下面这些。

现有 MTServe、RelayGR 和 NVIDIA HSTU KV manager 主要解决静态模型下的 KV 存储、路由或预计算，并不直接处理在线参数更新后的 KV 一致性。因此：

- 使用 NVIDIA HSTU KV manager 或等价实现作为所有方法共享的 serving backend；
- `Stale-KV` 表示把 MTServe-style KV reuse 直接用于在线 embedding 更新；
- `Naive-Invalidate` 表示现有静态 serving 在 dense 更新后最直接的正确性扩展；
- MTServe、RelayGR 在 Related Work 中讨论，不强行做无法公平复现的端到端数字对比。

##### Sparse-side baseline

1. **Stale-KV**
   - embedding 表正常更新；
   - candidate 使用最新 embedding；
   - 历史 KV 永不刷新，也没有 Adapter。
   - 作用：质量下界，也是 AngularAdapter 必须击败的最低标准。

2. **Periodic-Budget**
   - 周期性执行完整 KV 重算；
   - 调整刷新周期，使其平均 GPU 开销与 AngularAdapter 相同；
   - 两次重算之间继续复用 stale KV。
   - 作用：代表最简单的刷新策略，并通过等计算预算避免不公平比较。

3. **FullAttn**
   - 使用已有 `RecencyDeltaAttentionV2`；
   - attention 处理全部历史 token，而不是 top-K。
   - 作用：当前最强 learned baseline。AngularAdapter 即使质量略低，也必须证明延迟和内存明显更低。

4. **Fresh Oracle**
   - 保持同一个 dense `θ_e`；
   - 每次都用最新 embedding 完整重算 KV。
   - 作用：只作为质量上界，不算普通 baseline。

5. **AngularAdapter / Ours**
   - top-K delta + position/recency + user-conditioned attention；
   - drift 超过阈值时执行 exact fallback。

`Mean-Delta MLP`、去 position、去 recency、去 tangent 等属于消融，不放在主 baseline 图中。

##### Dense-side baseline

1. **Naive-Invalidate**
   - dense publish 时旧 KV 全部失效；
   - 用户下次请求在关键路径执行完整 prefill。
   - 作用：展示传统直接切换造成的 P99 spike。

2. **Dual-Fixed**
   - 同样保留 Blue/Green 两份 dense 和 KV；
   - 最近活跃用户优先；
   - 固定使用 10% GPU 做 background prefill；
   - 没有 QoS controller，也没有 `p_hit / cost` admission。
   - 作用：这是最重要的系统 baseline，用来证明收益不是简单来自“双模型+SWR”。

3. **No-Dense-Update**
   - 不发布新 dense；
   - 只作为无迁移开销但质量较低的参考线。

4. **GRUpdate-Dense / Ours**
   - `p_hit / measured_cost` admission；
   - P99/SLO-aware background controller；
   - version-consistent Blue/Green routing。

##### End-to-end 方法

最终 Table 2 对每个数据集只保留 4 种方法：

1. **Frozen**：embedding、dense 全部冻结。
2. **Naive-Fresh**：embedding/dense 正常更新，每次失效都精确重算。
3. **Practical Baseline**：Periodic-Budget + Dual-Fixed。
4. **GRUpdate**：AngularAdapter + QoS-aware dense migration。

这样读者能够直接看到：

- Frozen 的质量损失；
- Naive-Fresh 的系统开销；
- 简单工程方案能做到什么；
- GRUpdate 是否同时获得质量和 QoS。

#### 6.3 实验一：Full GRUpdate 端到端

这是最重要的实验，对应 Figure 4 和 Table 2。

三个数据集报告：

- NDCG@10；
- P99 sojourn latency；
- SLO violation；
- P99 SLO 下的最大可持续 QPS；
- 额外 HBM。

Figure 4 建议 3 个 panel：

1. 三个数据集 NDCG@10；
2. 三个数据集的 peak P99/SLO；
3. 三个数据集的 NDCG recovery—P99/SLO Pareto。

#### 6.4 实验二：AngularAdapter

只回答两个问题：

1. 相比 Stale-KV 和 Periodic-Budget，恢复多少真实 NDCG？
2. 相比 FullAttn 和 Fresh Oracle，节省多少延迟？

主文只测试：

- 三个数据集的 NDCG@10；
- 默认 `K=64/128` 与 `FullAttn`；
- `L=512/2048/8192` 三个序列长度；
- 完整 `delta lookup + top-K + Adapter` P99；
- 一条长时间曲线证明 fallback 可以控制误差累积。

Figure 5 建议 3 个 panel：

1. 三个数据集上不同方法的 NDCG@10；
2. 序列长度—P99 的 model-only microbenchmark；
3. 三个数据集的连续请求次数—NDCG retention/fallback。

完整 K sweep 和结构消融放附录。

#### 6.5 实验三：Dense Migration

比较：

1. `Naive-Invalidate`
2. `Dual-Fixed`（GPU 后台固定份额）
3. `GRUpdate-Dense`（此前的 GPU QoS-aware 方案，必须正面对比）
4. `CPU-random` / `CPU-score`（不区分 tier）
5. `Ours`：CPU rebuild + tiered score + trickle commit

只测试三个负载：50% / 80% / 95% SLO capacity。

报告：

- publish 后 **host 侧** P99（不是 CUDA-event-only）；
- SLO violation；
- Green traffic coverage；
- T90 migration time；
- Dense Freshness Regret；
- miss 比例（Blue 退役后仍未迁完的用户）。

隔离实验（microbenchmark）必须包含请求自己的 H2D，并逐层叠加 NUMA / RDT / 分块 copy。

硬件口径：2 卡 RTX 4090 + Xeon 6438Y+ 实测；用校准过的模拟器外推 8 卡和 4/8/16 cores per GPU。模拟器相对 1–2 卡实测的误差必须写进正文。不要写 32×8 A100。

Figure 6 建议 3 个 panel：

1. 三个数据集的 peak P99/SLO；
2. 三个数据集的 Green traffic coverage over time；
3. 三个数据集在不同负载下的 SLO violation。

每个数据集的 T90 在 Table 2 报告。

更多 QPS 点、HBM budget、dense 周期和 predictor 退化放附录。

#### 6.6 实验四：Throughput 与 Scaling

吞吐量必须定义为 **满足 P99 SLO 和 violation-rate 约束时的最大可持续 completed QPS**，不能使用 offered QPS 或不受 SLO 约束的峰值吞吐。

Figure 7 建议 3 个 panel：

1. 三个数据集上 `Naive-Fresh`、`Practical` 和 `GRUpdate` 的 SLO-compliant max QPS；
2. Small/Base/Large 三种 HSTU 配置下的 normalized SLO QPS；
3. 1/2/4/8 GPU 的吞吐量 speedup 和 scale-out efficiency。

测量时逐级提高 offered QPS，只有同时满足以下条件的最后一个负载点才计为 max QPS：

- P99 不超过 SLO；
- SLO violation rate 不超过预设阈值；
- 队列长度稳定，没有持续增长；
- completed QPS 与 offered QPS 基本一致。

如果只能获得 1–4 GPU，就只报告 1/2/4 GPU；不要用小规模结果外推 32 节点。

#### 6.7 实验五：Sensitivity Study

主文只对三个核心控制参数做 one-factor-at-a-time sensitivity：

1. `K = 32/64/128/256`：NDCG recovery 与 Adapter P99；
2. fallback threshold `τ`：NDCG retention 与 fallback rate；
3. controller headroom `ρ = 0.6/0.7/0.8/0.9`：T90 与 SLO violation。

Figure 8 的三个 panel 分别对应以上三个参数，并覆盖三个数据集。其他更新周期、burst、HBM budget 和 predictor error 放附录，不做全网格搜索。

#### 6.8 最小消融

主文只放一个小表：

- AngularAdapter 完整版；
- 改成 mean pooling；
- 去掉 position/recency；
- Dense controller 改为固定 10%。

只需要在 KuaiRand-27K 默认配置上运行。其他消融放附录。

训练结果运行 3 个随机种子，系统结果独立运行 3 次并报告误差范围。没有必要把所有配置都运行 5 次。

### 7. Related Work

分三类：

1. Generative recommender 与 HSTU serving；
2. Streaming recommendation/model update；
3. KV Cache、模型热更新和 live migration。

需要讨论 MTServe、RelayGR、TransX、NVIDIA HSTU KV manager，以及相关 live-migration/weight-reload 工作。

每一类最后都要说明已有方法没有解决什么，而不是只罗列论文。

### 8. Conclusion

一段即可：

1. 重述在线更新导致 KV 失效的问题；
2. 重述 AngularAdapter 和 dense migration；
3. 给出最重要的质量和 P99 数字；
4. 不引入新方法或新实验。

---

## 3. 主文图表计划

### 8 张图

1. **Figure 1：问题与系统背景**  
   HSTU KV 路径、两类更新失效和 GRUpdate 总览。
2. **Figure 2：Motivation**  
   在线更新质量收益、delta→angle→quality、prefill/append 差距、用户热点。
3. **Figure 3：GRUpdate 方法**  
   上半部分画 AngularAdapter；下半部分画 Dense Migration、QoS controller 和版本切换。
4. **Figure 4：端到端主结果**  
   三数据集 NDCG、peak P99/SLO、质量—延迟 Pareto。
5. **Figure 5：Sparse-side 结果**  
   三数据集质量、L—P99、长时间误差与 fallback。
6. **Figure 6：Dense-side 结果**  
   Publish P99、migration coverage、T90 与 SLO violation。
7. **Figure 7：Throughput 与 Scaling**  
   三数据集 SLO-compliant QPS、模型规模和 1/2/4/8 GPU scale-out。
8. **Figure 8：Sensitivity Study**  
   top-K、fallback threshold 和 controller headroom。

### 2 张表

1. **Table 1**：数据集、模型、硬件、replay 配置和 baseline 定义。
2. **Table 2**：端到端质量、P99、SLO、Max QPS、T90、HBM，以及最小消融。

### 实验图表 mockup

以下图片只展示最终论文应采用的 **panel、坐标轴、方法顺序和信息层级**。图中曲线均为虚构占位数据，不能进入论文结果或用于支撑任何 claim。对应的可修改脚本是 `results/paper_figures/experiment_mockups/plot.py`。

#### Figure 4：端到端主结果

![Figure 4 端到端结果版式](results/paper_figures/experiment_mockups/figure4_e2e_mockup.png)

- (a) 用三数据集 NDCG 证明更新确实带来质量收益；
- (b) 用三数据集 peak P99/SLO 暴露 Naive-Fresh 的 tail spike；
- (c) 用三数据集的质量—P99 平面证明 GRUpdate 位于 SLO 内且接近质量上界；
- 最终 caption 必须写明 SLO、更新周期、负载和误差线定义。

#### Figure 5：AngularAdapter

![Figure 5 AngularAdapter 结果版式](results/paper_figures/experiment_mockups/figure5_sparse_mockup.png)

- (a) 在三数据集对比 Stale-KV、Periodic-Budget、FullAttn、Fresh Oracle 和 AngularAdapter；
- (b) 横轴只保留 `L=512/2K/8K`，延迟必须包含 lookup、top-K 和 Adapter；这是 model-only microbenchmark，不按数据集重复；
- (c) 在三数据集展示连续请求下的误差积累，以及 exact fallback 能否恢复质量。
- 如果 AngularAdapter 质量低于 FullAttn，图中必须同时显示其 P99 优势，不能只报质量。

#### Figure 6：Dense Migration

![Figure 6 Dense Migration 结果版式](results/paper_figures/experiment_mockups/figure6_dense_mockup.png)

- (a) 在三数据集比较 publish 后 `Naive-Invalidate`、`Dual-Fixed` 和 `GRUpdate-Dense` 的 peak P99/SLO；
- (b) 在三数据集展示 Green epoch 实际承载流量的覆盖速度，而不是只展示后台任务完成率；
- (c) 在三数据集的 50%/80%/95% load 下报告 SLO violation，T90 放入 Table 2。
- P99 SLO 必须在图中画成水平线，dense publish 必须明确标出 `t=0`。

#### Figure 7：Throughput 与 Scaling

![Figure 7 Throughput 与 Scaling 版式](results/paper_figures/experiment_mockups/figure7_throughput_scaling_mockup.png)

- (a) 报告三数据集在 P99 SLO 下的最大可持续 completed QPS；
- (b) 使用 Small/Base/Large HSTU 验证模型增大后收益是否仍存在；
- (c) 报告 1/2/4/8 GPU throughput speedup，并与 ideal scaling 比较；
- 必须同时检查队列是否稳定，不能把超过处理能力的 offered QPS 当成吞吐量。

#### Figure 8：Sensitivity Study

![Figure 8 Sensitivity Study 版式](results/paper_figures/experiment_mockups/figure8_sensitivity_mockup.png)

- (a) `K=32/64/128/256` 的 quality–cost trade-off；
- (b) fallback threshold `τ` 对 NDCG retention 和 fallback rate 的影响；
- (c) QoS headroom `ρ` 对 T90 和 SLO violation 的 Pareto；
- 三个 panel 都覆盖三个数据集，但每次只改变一个参数，避免全网格实验。

#### Table 1：实验设置与 baseline

![Table 1 实验设置版式](results/paper_figures/experiment_mockups/table1_setup_mockup.png)

- 上半部分给数据集规模、时间切分和 replay 方式；
- 下半部分给共同模型/硬件、更新 workload 和 baseline；
- 所有方法必须共享硬件、arrival trace、模型和 update epoch；
- `TBD` 必须替换为实测配置，不能把完整数据集规模写成 replay 子集规模。

#### Table 2：端到端结果与最小消融

![Table 2 端到端结果版式](results/paper_figures/experiment_mockups/table2_results_mockup.png)

- 每个数据集分别包含 Frozen、Naive-Fresh、Practical 和 GRUpdate 四行；
- 表格最后三行只保留能够分别验证 Adapter 与 QoS controller 的最小消融；
- NDCG、P99、SLO violation、Max QPS 和 T90 全部按数据集分别报告；
- 最优值加粗，次优值下划线；每列标清 `↑/↓`，正文解释 HBM 的绝对值和增量。

---

## 4. 当前最严重的问题

1. Figure 3 的绘图代码存在人工 `DENSE_LIFT`、`DENSE_FLOOR` 和曲线重塑，必须删除。
2. AngularAdapter、dense 和 KV 的版本关系没有闭合。
3. `e_birth` 与 top-K 的真实获取成本没有进入系统设计和实验。
4. AngularAdapter 只修正最终 user vector，内部 stale KV 误差可能跨请求累积。
5. Dense 集合 `A` 外的用户可能永远停留在旧模型，旧 epoch 无法回收。
6. 控制目标是 P99，但当前设计主要反馈平均延迟 EWMA。
7. AngularAdapter 当前质量弱于 Full-L AttentionV2，必须证明显著的延迟优势。
8. Dense 系统数字来自 2 卡 RTX 4090 实测 + 校准模拟器的 8 卡外推；正文必须给出模拟器误差，不得再写 32×8 A100。
9. Table 1 的数据集用户数明显可疑，需要核对完整数据集与 replay 子集。
10. Evaluation §5.2–5.5 基本为空，目前没有 Full GRUpdate 端到端结果。

---

## 5. TODO

### P0：先判断两个方法是否成立

- [ ] 删除人工 curve lift/floor，并核对数据集和 replay 口径。
- [ ] 闭合 `(θ_e, A_e, KV_e)` 版本、epoch 回收和 fallback 协议。
- [ ] 将 delta lookup、top-K 和 fallback 计入真实请求开销。
- [ ] 跑 AngularAdapter vs FullAttn：三数据集 NDCG + 三个序列长度 P99。
- [ ] 跑 GRUpdate-Dense vs Dual-Fixed：50%/80%/95% load 下的 P99 和 T90。

**Go/No-Go 标准：**

- 如果 AngularAdapter 仍弱于 AttentionV2，且没有显著延迟/内存优势，应先改方法，不要继续扩图。
- 如果 dense migration 不能显著优于普通 SWR/fixed-share，将其降为部署机制，把 AngularAdapter 作为唯一核心创新。

### P1：完成五组主实验

- [ ] 集成 AngularAdapter 与 Dense migration 的统一 serving path。
- [ ] 完成 Frozen / Naive-Fresh / Practical Baseline / GRUpdate 的端到端 replay。
- [ ] 完成三数据集的 SLO-compliant throughput 测量。
- [ ] 完成 Small/Base/Large 模型和 1/2/4/8 GPU scaling。
- [ ] 完成 `K`、fallback `τ` 和 QoS headroom `ρ` sensitivity。
- [ ] 生成 Figure 4–8 和 Table 1–2。
- [ ] 核心结果独立运行 3 次并报告误差范围。
- [ ] 在 2 卡机器上重跑核心结果；8 卡只用校准模拟器，并报告误差。

### P2：补齐正文

- [ ] 按新结构重写 Introduction。
- [ ] 完成 Design、Implementation 和 Evaluation §6.1–6.8。
- [ ] 完成 Related Work。
- [ ] 清理所有 `()`, `(?)`, `Appendix ??`、空 Figure 9 和重复 Figure 11。
- [ ] 统一术语、公式、代码 loss 和图中的模型结构。
- [ ] 最后写 Abstract 和 Conclusion。

### 主文明确不做

- 不做 32 节点扩展，只做资源允许的 1/2/4/8 GPU scaling；
- 不做所有 sparse/dense 更新周期组合；
- 不做 6 个 K 值和 5 个序列长度的全网格；
- 不放十几个 dense scheduler baseline；
- 不把每个结构项都做成主文消融；
- 不要求所有实验 5 次重复。

这些内容只有在主实验完成且时间充足时才进入附录。

---

## 6. 推荐执行顺序

```text
版本协议与数据口径
        ↓
AngularAdapter 质量—延迟 Go/No-Go
        ↓
Dense migration QoS Go/No-Go
        ↓
集成 Full GRUpdate
        ↓
端到端 Figure 4
        ↓
补 Figure 5–8 和 Table 1–2
        ↓
重写正文
        ↓
最后写 Abstract 和 Conclusion
```

当前不要继续增加 Motivation 图。最先应该完成版本协议、Figure 3 数据修复和 AngularAdapter 的真实质量—延迟对比。
