#!/bin/bash
#SBATCH --job-name=kr-truekv-v20x10
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_true_kv_stationary_v20x10_%j.out
#SBATCH --error=logs/kuairand_true_kv_stationary_v20x10_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_stationary_v20x10/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairand_true_kv_stationary_v20x10

echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"

# Finer visits within max_seq=200: 20 × 10 = 200 (same horizon as v2's 40×5)
python scripts/run_kuairand_true_kv_stationary.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --expected-ckpt-md5 40f774d43c7ad55a318138d95a6d678e \
  --max-users 1000 \
  --max-items 80000 \
  --min-item-freq 5 \
  --max-seq-len 200 \
  --visit-len 20 \
  --n-visits 10 \
  --n-probe 40 \
  --min-probe-tokens 201 \
  --prefixes-per-user 48 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 32 \
  --num-negatives 2048 \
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
