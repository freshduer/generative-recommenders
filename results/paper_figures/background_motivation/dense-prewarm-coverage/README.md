# Recency-KV prewarm coverage

Sweep how many **last-60-min recency users** get a green-namespace full prefill
before each hourly dense publish, on KuaiRand-27K, RecFlow, and Taobao.

Protocol matches `dense-kv-spike` / `dense-kv-mitigation`: busiest contiguous
180-minute window, first publish at minute 30 then every 60 minutes, users seen
before the window already have blue KV. Prewarm is **not** the full catalog.

- **User coverage**: fraction of recency users with green KV ready at cutover.
- **Traffic coverage**: fraction of the next hour's requests from that set.
- Policies: naive invalidate (0 prewarm, leftover discarded) vs SWR leftover +
  10% GPU drain at 0/10/25/50/75/100% recency coverage.
- GPU: `DualDenseServer` on **cuda:0**. Serving append uses stream priority -1;
  green prefill uses priority 0. Wall-clock uses the concurrent users/s rate.

```bash
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh && conda activate hstu_py310
python results/paper_figures/background_motivation/dense-prewarm-coverage/measure_prewarm.py
python results/paper_figures/background_motivation/dense-prewarm-coverage/build_data.py
python results/paper_figures/background_motivation/dense-prewarm-coverage/plot.py
```

Figures: A is concurrent prewarm wall-clock. B is \(T_{\mathrm{cover}}(0.99)\).
The new dense is only visible at the hourly publish. Recency prefill
starts then (low-pri stream), not before. C top: all SWR lines rise at
Update; higher coverage keeps the busy-append tax longer. C bottom:
stale-on-old-epoch % from that same instant. D is the serving tax.

`prewarm_bench.json` has exclusive vs concurrent warmup rates and serving
P50/P99. Drain success: `T_cover(0.99) < 60` min. Do not read 100% recency
coverage as “all catalog users replaced”.
