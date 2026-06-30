# RcLLM Inference Accuracy vs Baseline

- Job: local
- Time: 2026-06-30 16:16:59
- Baseline ckpt: `ckpts/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100`
- RcLLM ckpt: `ckpts/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100`
- Global KV table: `results/rcllm_ab/wired_test/global_item_kv` (1.51 MB)

## Metrics (full eval)
| Path | HR@10 | HR@50 | NDCG@10 | NDCG@50 | MRR |
|------|-------|-------|---------|---------|-----|
| baseline_full | 0.2983 | 0.5702 | 0.1667 | 0.2267 | 0.1422 |
| rcllm_full | 0.2960 | 0.5654 | 0.1636 | 0.2231 | 0.1387 |
| rcllm_global_kv | 0.2960 | 0.5654 | 0.1636 | 0.2231 | 0.1387 |

## Deltas

- RcLLM full vs baseline ΔHR@10: **-0.0023**
- RcLLM global-KV vs RcLLM full ΔHR@10: **+0.0000**

## Go/No-Go

**GO** — model ΔHR@10≥-1%; global-KV path matches full encode.
