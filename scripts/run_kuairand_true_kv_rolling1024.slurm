#!/bin/bash
#SBATCH --job-name=kr-roll1024
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kuairand_true_kv_rolling1024_s2048_%j.out
#SBATCH --error=logs/kuairand_true_kv_rolling1024_s2048_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_rolling1024_s2048/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairand_b5_l1024/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairand_true_kv_rolling1024_s2048

echo "NOTE: L=1024 ckpt is weak (best HR@10~0.018 @ ep5); run is diagnostic."
echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"

python scripts/run_kuairand_true_kv_rolling200.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --expected-ckpt-md5 1312a2c1adfe05b2e35e8b061248e047 \
  --max-users 1000 \
  --max-items 80000 \
  --min-item-freq 5 \
  --max-seq-len 1024 \
  --stream-len 2048 \
  --visit-len 32 \
  --n-visits 64 \
  --n-probe 16 \
  --min-probe-tokens 2100 \
  --prefixes-per-user 16 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 8 \
  --num-negatives 2048 \
  --softmax-temperature 0.05 \
  --emb-lr 1e-4 \
  --dense-lr 1e-5 \
  --weight-decay 1e-4 \
  --burn-in-steps 300 \
  --gap 40 \
  --log-every 1 \
  --device cuda:0

# rename plot for clarity
if [[ -f "${OUT}/plots/H_rolling200_angle_ndcg_overlap.png" ]]; then
  mv -f "${OUT}/plots/H_rolling200_angle_ndcg_overlap.png" \
        "${OUT}/plots/H_rolling1024_angle_ndcg_overlap.png"
fi

echo "checkpoint md5 (post-run):"
md5sum "${CKPT}"
echo "done $(date)"
ls -la "${OUT}/" "${OUT}/plots/" || true
