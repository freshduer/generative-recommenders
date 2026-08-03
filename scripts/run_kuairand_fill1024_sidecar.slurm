#!/bin/bash
#SBATCH --job-name=kr-fill1024-side
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=4:00:00
#SBATCH --output=logs/kuairand_fill1024_sidecar_%j.out
#SBATCH --error=logs/kuairand_fill1024_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_fill1024_sidecar/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

python scripts/run_kuairand_fill1024_sidecar.py \
  --checkpoint results/attention_qk_heatmap/kuairand_b5_l1024/checkpoint_best.pt \
  --output-dir results/freshness_sidecar/kuairand_fill1024_sidecar \
  --expected-ckpt-md5 1312a2c1adfe05b2e35e8b061248e047 \
  --max-seq-len 1024 \
  --stream-len 1020 \
  --visit-len 20 \
  --n-visits 51 \
  --n-probe 32 \
  --min-probe-tokens 1100 \
  --burn-in-steps 200 \
  --gap 15 \
  --batch-size 8 \
  --epochs 40 \
  --hidden 256 \
  --device cuda:0

echo "done $(date)"
ls -la results/freshness_sidecar/kuairand_fill1024_sidecar/ plots/ 2>/dev/null || \
  ls -la results/freshness_sidecar/kuairand_fill1024_sidecar/
