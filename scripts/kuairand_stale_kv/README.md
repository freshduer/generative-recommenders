# KuaiRand-1K frozen true-KV experiment

Canonical pipeline for measuring user-embedding drift when **training still
updates every parameter**, but **serving freezes dense layers** and only
receives item-embedding copies.

Protocol:

1. Train the HSTU anchor and item vocabulary only on April 8–21.
2. Keep a Trainer that continues SampledSoftmax updates on dense + embeddings.
3. Keep a Serving copy whose dense parameters stay pinned at the April
   checkpoint. After each trainer step, copy item embeddings into Serving.
4. Process April 22–30 clicks in global timestamp order to train Trainer,
   sync embeddings, and calibrate delta-embedding sidecars on Serving.
5. Freeze sidecar parameters and test on May 1–8. Trainer still updates;
   Serving dense stays frozen.
6. Append every probe click through the real HSTU cache API on Serving. Run
   expensive full-recompute and ranking measurements every 20 probe clicks.
7. Compare no rebuild, periodic rebuild, and cheap staleness-threshold rebuild.

Important distinctions:

- Oracle is full recompute on Serving with the same pinned dense and the
  current synced embeddings. Trainer dense drift is isolated from KV error.
- `NDCG@10` uses the immediately following raw positive click. OOV next
  clicks are unevaluable, not replaced by a later in-vocab item. Angle and
  oracle-fidelity are still recorded at those observation slots.
- Probe users are ranked from April calibration/anchor activity only. Short
  May trajectories are censored and reported as coverage, not used to pick
  the cohort.
- Serving evaluates first, then queues the click for trainer updates.
- `fidelity_ndcg10_vs_oracle` measures agreement with that Serving recompute.
- A 20-click cohort is an observation interval, not a real user session.
- Local curve fluctuations are expected. Trend claims use slopes, Spearman
  correlation, and confidence intervals.

Typical L=1024 main run (Trainer updates dense+emb; Serving pins dense).
L=200 is only a debug path. Prefill 40 plus 48 test observations fills to
1000 tokens without evicting the window. Short May trajectories are censored.

```bash
sbatch scripts/kuairand_stale_kv/run_anchor.slurm
sbatch --dependency=afterok:<anchor_job> \
  scripts/kuairand_stale_kv/run_calibrate.slurm
sbatch --dependency=afterok:<calibration_job> \
  scripts/kuairand_stale_kv/run_test_policy.slurm
python scripts/kuairand_stale_kv/analyze.py \
  --root results/kuairand_stale_kv/l1024_dual_seed20260814
```

Three seeds, after the L=1024 anchor exists:

```bash
sbatch scripts/kuairand_stale_kv/run_seed_calibrate.slurm
# after each seed calibration, set SEED=... and submit run_test_policy.slurm
```

L=1024 uses smaller `TRAIN_BATCH_SIZE` and `--num-negatives-train` than L=200.
Keep `PREFILL_LEN + 20 * TEST_OBSERVATIONS <= 1024`.
