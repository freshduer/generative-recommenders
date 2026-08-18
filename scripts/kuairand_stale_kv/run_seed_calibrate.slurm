#!/bin/bash
#SBATCH --job-name=kr-kv-seeds
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --array=0-2
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --exclude=gpu27
#SBATCH --output=logs/kuairand_stale_kv_seed_calibrate_%A_%a.out
#SBATCH --error=logs/kuairand_stale_kv_seed_calibrate_%A_%a.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_stale_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

SEEDS=(20260814 20260815 20260816)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
export SEED
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
export RUN_ROOT="results/kuairand_stale_kv/l${MAX_SEQ_LEN}_dual_seed${SEED}"
bash scripts/kuairand_stale_kv/run_calibrate.slurm
