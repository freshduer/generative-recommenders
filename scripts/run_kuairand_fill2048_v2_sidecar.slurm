#!/bin/bash
#SBATCH --job-name=kr-v2-fill-ndcg
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=8:00:00
#SBATCH --exclude=gpu25
#SBATCH --output=logs/kuairand_fill2048_v2_ndcg_%j.out
#SBATCH --error=logs/kuairand_fill2048_v2_ndcg_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_fill2048_v2_sidecar/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairand_b5_l2048_v2/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairand_fill2048_v2_sidecar
echo "NOTE: mid-train L2048 v2 best (HR@10~0.011 @ep5); diagnostic fill+sidecar"
md5sum "${CKPT}"

# Match L1024 fill HPs more closely for emb drift: batch=8 gap=15
python scripts/run_kuairand_fill1024_sidecar.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --expected-ckpt-md5 f14676a9b98a649b04d73adabadf3e91 \
  --max-seq-len 2048 \
  --stream-len 2040 \
  --visit-len 20 \
  --n-visits 102 \
  --n-probe 32 \
  --min-probe-tokens 2100 \
  --prefixes-per-user 16 \
  --batch-size 4 \
  --num-negatives 2048 \
  --burn-in-steps 200 \
  --gap 40 \
  --epochs 40 \
  --hidden 256 \
  --device cuda:0

if [[ -f "${OUT}/plots/H_fill1024_sidecar_angle_ndcg_overlap.png" ]]; then
  mv -f "${OUT}/plots/H_fill1024_sidecar_angle_ndcg_overlap.png" \
        "${OUT}/plots/H_fill2048_v2_sidecar_angle_ndcg_overlap.png"
fi
if [[ -f "${OUT}/plots/H_fill2048_ndcg_overlap.png" ]]; then
  mv -f "${OUT}/plots/H_fill2048_ndcg_overlap.png" \
        "${OUT}/plots/H_fill2048_v2_baseline_ndcg_overlap.png"
fi

echo "done $(date)"
python3 - <<'PY'
import json
d=json.load(open('results/freshness_sidecar/kuairand_fill2048_v2_sidecar/metrics.json'))
print(json.dumps(d.get('summary',{}), indent=2))
rows=d.get('baseline_fill') or []
if rows:
  angs=[r['angle_mean'] for r in rows]; nds=[r['ndcg10_mean'] for r in rows]
  print(f"baseline angle max={max(angs):.3f} ndcg min={min(nds):.4f}")
PY
ls -la "${OUT}/plots/" || true
