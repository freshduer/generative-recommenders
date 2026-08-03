#!/bin/bash
#SBATCH --job-name=ndcg-ml
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --nodelist=gpu23
#SBATCH --output=logs/true_kv_ndcg_ml_%j.out
#SBATCH --error=logs/true_kv_ndcg_ml_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/ml1m_true_kv_ndcg/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
python scripts/plot_true_kv_ndcg.py --dataset ml1m --device cuda:0
ls -la results/freshness_sidecar/ml1m_true_kv_ndcg/plots/
