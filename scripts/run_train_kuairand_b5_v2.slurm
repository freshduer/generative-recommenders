#!/bin/bash
#SBATCH --job-name=kr-b5-v2
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kuairand_b5_v2_%j.out
#SBATCH --error=logs/kuairand_b5_v2_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairand_b5_full_v2

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

OUT=results/attention_qk_heatmap/kuairand_b5_full_v2

# Fresh train (does NOT touch kuairand_b5_full/ or ep100/).
# Train/eval gap: catalog=80k; use large sampled-softmax negatives.
#   - train negatives 4096 (was 128/512); batch 64 for memory
#   - weight_decay 1e-4, lr 5e-4, lr decay every 20 ep
#   - early stop on full-catalog HR@10 (patience 4 evals)
#   - report sampled HR@10 (999 negs) + full HR
#   - heatmaps from checkpoint_best
rm -f "${OUT}/train_log.jsonl" "${OUT}/best_summary.json" "${OUT}/metrics.json"
python scripts/train_kuairand_hstu_b5_full.py \
  --output-dir "${OUT}" \
  --max-users 1000 \
  --max-seq-len 200 \
  --max-items 80000 \
  --min-item-freq 5 \
  --prefixes-per-user 48 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 64 \
  --lr 5e-4 \
  --weight-decay 1e-4 \
  --num-negatives 4096 \
  --softmax-temperature 0.05 \
  --num-epochs 80 \
  --eval-every 5 \
  --save-every 10 \
  --early-stop-patience 4 \
  --lr-decay-every 20 \
  --lr-decay-factor 0.5 \
  --eval-sampled-negatives 999 \
  --n-probe 128 \
  --heatmap-size 64 \
  --num-sample-heatmaps 3 \
  --min-sample-len 40 \
  --max-sample-len 96 \
  --sparsity-stride 8 \
  --max-sparsity-rows 12000 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "done $(date)"
echo "plots:"
ls -la "${OUT}/plots/" | head -40
echo "metrics:"
python -c "import json; m=json.load(open('${OUT}/metrics.json')); print('eval', m.get('final_eval')); print(open('${OUT}/best_summary.json').read())"
