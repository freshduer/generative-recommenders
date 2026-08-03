#!/bin/bash
# KuaiRand freshness at dim=50 / n_blocks=5 with Hybrid Attention+MLP sidecar.
set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

DEVICE="${1:-cuda:0}"
BASE=(
  --n-blocks 5
  --dim 50
  --n-probe 40
  --n-train-users 250
  --max-seq-len 128
  --visit-len 40
  --max-items 40000
  --batch-size 64
  --warmup-steps 300
  --emb-lr 0.003
  --sidecar-type hybrid
  --sidecar-epochs 40
  --mlp-hidden 512
  --attn-hidden 64
  --device "$DEVICE"
)

mkdir -p logs results/freshness_sidecar/kuairand_user_visit_d50_hybrid

echo "===== visit hybrid dim=50 ===== $(date)"
python -u scripts/run_kuairand_user_visit_motivation.py \
  --output-dir results/freshness_sidecar/kuairand_user_visit_d50_hybrid \
  --min-visits 6 \
  --steps-between-visits 200,400 \
  "${BASE[@]}" \
  2>&1 | tee logs/kuairand_user_visit_d50_hybrid.log

echo "===== DONE ===== $(date)"
ls -la results/freshness_sidecar/kuairand_user_visit_d50_hybrid/plots/
python - <<'PY'
import json
p = "results/freshness_sidecar/kuairand_user_visit_d50_hybrid/all_results.json"
with open(p) as f:
    d = json.load(f)
for gap, blob in d.items():
    print(f"\n=== gap={gap} ===")
    for r in blob["visit_summaries"]:
        print(
            f"  v{r['visit']}: stale={r['test_cosine_stale']:.4f} "
            f"mlp={r['test_cosine_mlp']:.4f} "
            f"recovery={r['test_cosine_error_recovery']:+.3f} "
            f"n={r['n_mlp_train_samples_accum']}"
        )
PY
