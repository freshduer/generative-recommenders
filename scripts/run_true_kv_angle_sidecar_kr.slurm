#!/bin/bash
#SBATCH --job-name=sidecar-kr
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --nodelist=gpu24
#SBATCH --output=logs/true_kv_angle_sidecar_kr_%j.out
#SBATCH --error=logs/true_kv_angle_sidecar_kr_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_true_kv_angle_sidecar/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
python scripts/run_true_kv_angle_sidecar.py --dataset kuairand --device cuda:0 --epochs 40 --hidden 256
ls -la results/freshness_sidecar/kuairand_true_kv_angle_sidecar/
