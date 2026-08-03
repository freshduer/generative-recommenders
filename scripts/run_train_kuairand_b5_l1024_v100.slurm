#!/bin/bash
#SBATCH --job-name=kr-b5-l1k-v
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/kuairand_b5_l1024_v100_%j.out
#SBATCH --error=logs/kuairand_b5_l1024_v100_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairand_b5_l1024/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
OUT=results/attention_qk_heatmap/kuairand_b5_l1024
# if 4090 job already writing, exit
if [[ -f "${OUT}/train_log.jsonl" ]]; then
  echo "train already started elsewhere"; exit 0
fi
python scripts/train_kuairand_hstu_b5_full.py \
  --output-dir "${OUT}" \
  --max-users 1000 --max-seq-len 1024 --max-items 80000 --min-item-freq 5 \
  --prefixes-per-user 16 --dim 50 --n-blocks 5 --dropout 0.2 \
  --batch-size 4 --lr 5e-4 --weight-decay 1e-4 --num-negatives 1024 \
  --softmax-temperature 0.05 --num-epochs 60 --eval-every 5 --save-every 5 \
  --early-stop-patience 4 --lr-decay-every 20 --lr-decay-factor 0.5 \
  --eval-sampled-negatives 999 --eval-batch-size 2 --n-probe 64 \
  --heatmap-size 64 --num-sample-heatmaps 2 --min-sample-len 64 --max-sample-len 128 \
  --sparsity-stride 16 --max-sparsity-rows 4000 --layers 0 1 2 3 4 \
  --device cuda:0
echo "done $(date)"
