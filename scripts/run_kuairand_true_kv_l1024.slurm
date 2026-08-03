#!/bin/bash
#SBATCH --job-name=kr-truekv-l1k
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairand_true_kv_l1024_%j.out
#SBATCH --error=logs/kuairand_true_kv_l1024_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_l1024_v32x32/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

CKPT=results/attention_qk_heatmap/kuairand_b5_l1024/checkpoint_best.pt
if [[ ! -f "$CKPT" ]]; then
  echo "missing $CKPT — train l1024 first"
  exit 1
fi

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
python scripts/run_kuairand_true_kv_l1024.py \
  --checkpoint "$CKPT" \
  --output-dir results/freshness_sidecar/kuairand_true_kv_l1024_v32x32 \
  --max-seq-len 1024 --visit-len 32 --n-visits 32 \
  --min-probe-tokens 1025 --n-probe 32 \
  --batch-size 8 --burn-in-steps 800 --gap 200 \
  --device cuda:0

echo "done $(date)"
ls -la results/freshness_sidecar/kuairand_true_kv_l1024_v32x32/plots/
