# KV Cache Pipeline Summary

- **Job ID**: 48152
- **Time**: 2026-06-30 11:46:41
- **Host**: gpu13
- **GPU**: NVIDIA GeForce RTX 4090

## Phase 0: Training Smoke — PASS
- data_files_ok: True
- last_train_loss: 3.4596943855285645
- exps_log_dir: `/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30`
- elapsed: 96.0s

## Phase 1: KV Cache Parity — PASS
- all_pass: True
- max_abs_diff (worst case): 5.364418e-07
  - split_50pct: PASS (max_abs=4.7684e-07, max_rel=3.1544e-05)
  - split_75pct: PASS (max_abs=5.3644e-07, max_rel=1.9479e-05)
  - append_1_token: PASS (max_abs=4.7684e-07, max_rel=1.2859e-05)

## Phase 2: Position Sensitivity
- with_pos cosine mean: 0.9838634953896205
- without_pos cosine mean: 0.9999999886751175
- **layer0_kv_position_independent**: False (threshold cosine > 0.99)
- Layer-0 K varies significantly with sequence position (positional encoding mixes into token input before uvqk)

## 下一步建议
1. Layer-0 K 随位置变化：若要做 item 级 KV cache，需将 positional signal 从 K 计算中解耦或按位置分桶缓存。
