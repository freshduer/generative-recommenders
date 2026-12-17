#!/bin/bash
#SBATCH --job-name=adapter-l1024
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/adapter_motivation_long_%j.out
#SBATCH --error=logs/adapter_motivation_long_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export ENABLE_TMA=0
export TRITON_PRINT_AUTOTUNING=0

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv || true
BEST_GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
  | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 > best) {best=$2+0; idx=$1}} END {print idx}')
export CUDA_VISIBLE_DEVICES=$BEST_GPU
echo "pinned CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

python scripts/kuairand_embedding_only_kv/measure_adapter_motivation.py \
  --device cuda:0 \
  --datasets kuairand,recflow \
  --phase recovery \
  --long-window 1024 \
  --n-sample 128 \
  --min-len 1024 \
  --batch-size 8 \
  --ks 1,2,4,8,16,32,64,128,256,512 \
  --rebuild-probe

python results/paper_figures/background_motivation/adapter-motivation/plot.py

echo done $(date)
ls -la results/paper_figures/background_motivation/adapter-motivation/*.{png,json} \
  2>/dev/null || true
