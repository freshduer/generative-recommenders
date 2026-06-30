# Attention vs KV Distance

- **Model**: `HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0`
- **Checkpoint**: `ckpts/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100`
- **Batches**: 25
- **Pairs sampled**: L0=3428934, L1=3428934

## Correlation (distance vs attention)

| Layer | Pearson r | Spearman ρ | Near mean | Far mean | Near/Far ratio |
|-------|-----------|------------|-----------|----------|----------------|
| 0 | 0.5906 | 0.7976 | -0.000649 | 0.000002 | -413.78x |
| 1 | 0.5832 | 0.4544 | -0.000768 | -0.000105 | infx |

## Interpretation

- **Signed attention** becomes less negative toward zero at larger distances (HSTU uses SiLU, not softmax — see |attention| plot).
- **|attention| near/far ratio** (dist≤5 vs ≥20): **29.4x** — nearby item KV receives stronger attention mass.
- Signed near/far ratio ≈ -413.78x (less meaningful with SiLU).

## Plots

- `results/attention_distance/baseline/plots/01_attention_vs_distance.png`
- `results/attention_distance/baseline/plots/02_correlation_scatter_and_k_cosine.png`
- `results/attention_distance/baseline/plots/03_attention_mass_heatmap.png`
- `results/attention_distance/baseline/plots/04_abs_attention_vs_distance.png`
