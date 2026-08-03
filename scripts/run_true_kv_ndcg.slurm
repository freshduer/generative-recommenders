#!/bin/bash
#SBATCH --job-name=truekv-ndcg
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --exclude=gpu11
#SBATCH --output=logs/true_kv_ndcg_%j.out
#SBATCH --error=logs/true_kv_ndcg_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_ndcg/plots results/freshness_sidecar/ml1m_true_kv_ndcg/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
python scripts/plot_true_kv_ndcg.py --dataset both --device cuda:0
echo "done $(date)"
ls -la results/freshness_sidecar/kuairand_true_kv_ndcg/plots/ results/freshness_sidecar/ml1m_true_kv_ndcg/plots/
