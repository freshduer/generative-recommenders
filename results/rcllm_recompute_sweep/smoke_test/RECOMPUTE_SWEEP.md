# RcLLM Selective Recompute Sweep

- Job: local
- Variant: itemkv-alllayers-smoke
- Time: 2026-06-30 20:04:49
- Baseline HR@10: 0.3047
- RcLLM full HR@10: 0.2773

| recompute_ratio | HR@10 | NDCG@10 | ΔHR@10 vs baseline | ΔHR@10 vs rcllm_full |
|-----------------|-------|---------|--------------------|-----------------------|
| 0.00 | 0.2773 | 0.1557 | -0.0273 | +0.0000 |
| 0.30 | 0.2246 | 0.1264 | -0.0801 | -0.0527 |
| 1.00 | 0.2773 | 0.1557 | -0.0273 | +0.0000 |
