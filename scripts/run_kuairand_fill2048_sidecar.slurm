#!/bin/bash
#SBATCH --job-name=kr-fill2048-side
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=8:00:00
#SBATCH --exclude=gpu28
#SBATCH --output=logs/kuairand_fill2048_sidecar_%j.out
#SBATCH --error=logs/kuairand_fill2048_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_fill2048_sidecar/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairand_b5_l2048/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairand_fill2048_sidecar
echo "NOTE: mid-train L2048 best ckpt + Δu sidecar (diagnostic)"
md5sum "${CKPT}"

python scripts/run_kuairand_fill1024_sidecar.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --expected-ckpt-md5 7279ebf270363fbdcd88f8c06ac95e2a \
  --max-seq-len 2048 \
  --stream-len 2040 \
  --visit-len 20 \
  --n-visits 102 \
  --n-probe 32 \
  --min-probe-tokens 2100 \
  --prefixes-per-user 16 \
  --batch-size 2 \
  --burn-in-steps 150 \
  --gap 12 \
  --epochs 40 \
  --hidden 256 \
  --device cuda:0

echo "done $(date)"
ls -la "${OUT}/" "${OUT}/plots/" || true
