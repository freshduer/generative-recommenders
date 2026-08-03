#!/bin/bash
#SBATCH --job-name=kr-truekv-stat
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kuairand_true_kv_stationary_v2_%j.out
#SBATCH --error=logs/kuairand_true_kv_stationary_v2_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_stationary_v2/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairand_true_kv_stationary_v2

echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"

python scripts/run_kuairand_true_kv_stationary.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --max-users 1000 \
  --max-items 80000 \
  --min-item-freq 5 \
  --max-seq-len 200 \
  --visit-len 40 \
  --n-visits 5 \
  --n-probe 40 \
  --min-probe-tokens 201 \
  --prefixes-per-user 48 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 64 \
  --num-negatives 4096 \
  --softmax-temperature 0.05 \
  --emb-lr 1e-4 \
  --weight-decay 1e-4 \
  --burn-in-steps 1000 \
  --gap 400 \
  --rebuild-every 2 \
  --device cuda:0

echo "checkpoint md5 (post-run):"
md5sum "${CKPT}"

echo "done $(date)"
echo "outputs:"
ls -la "${OUT}/" || true
ls -la "${OUT}/plots/" || true
