# HSTU Dense 低频更新：可声称边界与证明路径

> 分支：`exp/hstu-dense-two-timescale-ablation`  
> 日期：2026-08-03  
> 目标：把「dense 可阶段性 freeze / 比 embedding 更低频更新」从设计假设变成可写进论文的实证结论。

## 1. 命题拆分

不要写成笼统的「dense 可以不动」。拆成两个可检验命题：

1. **Freshness 主要由 sparse 承担**：固定 dense 后仅高频更新 item emb，相对 joint 全更新，短/中期 ranking 损失可接受。
2. **Dense 需要周期性 refresh，但不需与 emb 同频**：永不更新 dense 会在更长 horizon 累积损失；以较低频率解冻一小段（或更小 dense LR）可接近 joint。

成功标准（可按结果微调）：

- 短窗口：`emb_only ≈ joint`
- 长窗口：`periodic_dense(K) ≈ joint`，且明显优于 `freeze_all` / `never-refresh dense`
- 下界：`freeze_all` 明显更差，证明收益来自 emb 更新而非「模型不需要更新」

## 2. 文献先例（可引用，但边界要写清）

| 来源 | 能支撑什么 | 不能支撑什么 |
|------|------------|--------------|
| ByteDance Monolith ([arXiv:2209.07663](https://arxiv.org/abs/2209.07663)) | sparse/dense 分频是工业常识：embedding 分钟级同步、dense 天级；理由是 momentum 下 dense 更新慢、stale dense 可容忍 | DeepFM 类 CTR，**不是** HSTU / Generative Recommenders |
| Ekko (OSDI'22) / QuickUpdate (NSDI'24) | 在线模型更新的系统动机与延迟约束 | 参数分频本身对 HSTU 质量的结论 |
| PrefillShare / ICaRus | frozen encoder 与跨版本 KV 复用方向 | 与 vanilla HSTU latest-view **精确等价** |
| GEMs 等多时间尺度记忆 | 推荐记忆可分层时标 | 直接等于「HSTU dense 可 pin」 |
| HSTU / GR ([arXiv:2402.17152](https://arxiv.org/abs/2402.17152)) | 模型结构与 scaling | **未**证明 dense/emb 分频训练 |

仓库设计文档 [hstu_embedding_kv_linked_update_design.md](hstu_embedding_kv_linked_update_design.md) 将「dense 低频、emb 高频」写成生产约束；本文件与消融实验负责把它变成**有证据的默认策略**。

### Monolith 关键可用表述（转述，非 HSTU 证明）

Monolith §2.2.3 观察到：

- dense 在 momentum 优化下移动更慢（大批量数据放大 dense momentum，而每 batch 只有少量 sparse 行被更新）；
- 因此可以对 sparse 做更激进的分钟级同步，对 dense 用更低频（文中为 day-level）同步，并报告未观察到明显质量损失。

这为我们的 HSTU 假设提供**动机与先例**，不能替代 HSTU 上的对照实验。

## 3. 可声称 / 不可声称

**可以写（在消融成立时）：**

> Under streaming fine-tuning of HSTU, most short-term ranking gains come from item-embedding updates; pinning dense for hundreds of steps (or using a much smaller dense LR) incurs limited ranking loss relative to joint updates, while periodic dense refresh recovers near-joint quality. This mirrors industrial two-timescale practice (e.g. Monolith) and is validated here on HSTU.

**不可以写：**

- Dense never needs updating.
- The HSTU / GR paper proves two-timescale training.
- PrefillShare / ICaRus imply vanilla HSTU KV remains exact under emb-only updates.

## 4. 本仓库证明路径

实验入口：[`scripts/run_kuairand_dense_timescale_ablation.py`](../scripts/run_kuairand_dense_timescale_ablation.py)

Arms：

| Arm | Dense | Embedding |
|-----|-------|-----------|
| `joint` | 每 step，lr=`emb_lr` | 每 step |
| `emb_only` | freeze | 每 step |
| `dual_lr` | 每 step，lr=`dense_lr`≪`emb_lr` | 每 step |
| `periodic_dense` | 每 K step 解冻 M step | 每 step |
| `freeze_all` | freeze | freeze |

机制日志（同脚本）：

1. `‖g_dense‖ / ‖g_emb‖` 梯度范数比  
2. 相对 streaming 起点的 `‖Δθ_dense‖` vs `‖Δθ_emb‖`  
3. 周期性 leave-one-group 单步更新对 loss 的边际收益  

主数据 KuaiRand（anchor ckpt 只读）；ML-1M 复验另开入口或复用同一脚本换数据/ckpt。

## 5. 与 KV freshness 实验的关系

`run_*_true_kv_*` / freshness sidecar 脚本**假定** dense 已 pin，测量的是 emb 漂移下的 KV 陈旧与修复代价。  
本消融回答的是更上游的问题：**pin dense 本身是否合理**。二者互补，不要互相替代。
