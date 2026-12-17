# Dense-method figures

All PNGs/PDFs live in `figs/`. Data JSON lives in `data/`. Plot scripts sit in this folder.

```
plot_m1.py / plot_m2.py     why CPU, why ranked queue
plot_c1.py / plot_c2.py     isolation; leftover vs two CPUs
plot_8gpu.py                8-GPU node on 2× EPYC 9684X, CCD-granular split
plot_pipeline.py            serve / rebuild / H2D sketch
plot_timeline.py            one hour after publish
plot_appendix_*.py          kernel dump and six-panel bench
```

```bash
python results/paper_figures/dense-method/plot_all.py
```

Rebuild cost curves (optional): `python results/paper_figures/dense-method/build_m2.py`

## What each figure decides

| File | Look at | Decision |
|---|---|---|
| `figs/fig_m1_why_cpu` | Dense publish spikes latency; GPU rebuild steals QPS | Dual Blue/Green; GPU serve-only |
| `figs/fig_m2_user_value` | Traffic skew + cost span | `score = E[req] × dQ / cpu_ms` |
| `figs/fig_c1_interference` | Shared cores / same CCD hurt P99; UVA + other CCD do not | Separate process, cpuset outside serve L3 |
| `figs/fig_c2_budget_scale` | EPYC vs Xeon; 4 GPUs/socket | Per-socket leftover cap + AIMD |
| `figs/fig_8gpu_node` | 2× EPYC 9684X: 192 cores, 24 CCDs, 3 CCDs per GPU | Shard uid%8; 1 serve CCD + 2 rebuild CCDs per GPU → 16 workers/node |
| `figs/fig_cpu_pipeline` | Serve CCD, rebuild CCDs, slotted H2D | No extra machines |
| `figs/fig_dense_timeline` | Queue A then B; Blue until flip | Request path never waits |

Absolute milliseconds only from a healthy archive under `scripts/cpu_dense_update/data/<host>_<cpu>/`.
