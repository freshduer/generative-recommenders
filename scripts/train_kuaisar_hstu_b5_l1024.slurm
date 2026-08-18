#!/bin/bash
#SBATCH --job-name=kuaisar-train
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuaisar_b5_l1024_%j.out
#SBATCH --error=logs/kuaisar_b5_l1024_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuaisar_b5_l1024
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host=$(hostname) date=$(date)"
test -f tmp/kuaisar_hstu/sequences.csv
python scripts/train_seqcsv_hstu_b5.py \
  --dataset kuaisar \
  --seq-csv tmp/kuaisar_hstu/sequences.csv \
  --output-dir results/attention_qk_heatmap/kuaisar_b5_l1024 \
  --max-users 8000 \
  --min-user-len 328 \
  --max-seq-len 1024 \
  --max-items 80000 \
  --min-item-freq 5 \
  --prefixes-per-user 16 \
  --batch-size 4 \
  --num-epochs 60 \
  --skip-heatmaps \
  --device cuda:0
echo "done $(date)"
ls -lh results/attention_qk_heatmap/kuaisar_b5_l1024/checkpoint_best.pt
cat results/attention_qk_heatmap/kuaisar_b5_l1024/best_summary.json 2>/dev/null || true
