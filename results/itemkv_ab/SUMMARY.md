# ItemKV Accuracy Comparison

- **Job ID**: 48154
- **Time**: 2026-06-30 11:59:49

## Runs
- Baseline: `/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30`
- ItemKV: `/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30`

## Metrics (last eval)

| Metric | Baseline | ItemKV | Δ (ItemKV - Base) |
|--------|----------|--------|-------------------|
| eval/hr@10 | 0.1328 | 0.1172 | -0.0156 |
| eval/hr@50 | 0.2812 | 0.2891 | +0.0078 |
| eval/hr@200 | 0.5000 | 0.4844 | -0.0156 |
| eval/ndcg@10 | 0.0641 | 0.0571 | -0.0070 |
| eval/ndcg@50 | 0.0952 | 0.0939 | -0.0012 |
| eval/ndcg@200 | 0.1279 | 0.1231 | -0.0048 |

## Layer-0 Independence (ItemKV)
- pairwise cosine mean: **0.9999999815225601**
- pass (>0.99): **True**

## Go/No-Go: **NO-GO**
- HR@10 drop rel=0.1176 abs=0.0156
- NDCG@10 drop rel=0.1095 abs=0.0070
