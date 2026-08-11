i#!/bin/bash
#SBATCH --job-name=emb-map-mot
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/emb_angle_map_motivation_%j.out
#SBATCH --error=logs/emb_angle_map_motivation_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/emb_angle_map_motivation/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
python scripts/plot_emb_angle_map_motivation.py \
  --snap-dir results/freshness_sidecar/emb_angle_sensitivity/emb_snapshots \
  --output-dir results/freshness_sidecar/emb_angle_map_motivation \
  --device cuda:0 --max-batches 40 --mlp-epochs 150
echo done $(date)
ls -la results/freshness_sidecar/emb_angle_map_motivation/plots/
