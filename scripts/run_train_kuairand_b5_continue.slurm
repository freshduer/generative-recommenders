#!/bin/bash
#SBATCH --job-name=kr-b5-cont
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kuairand_b5_cont_%j.out
#SBATCH --error=logs/kuairand_b5_cont_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairand_b5_full_ep100

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

SRC_CKPT=results/attention_qk_heatmap/kuairand_b5_full/checkpoint.pt
OUT=results/attention_qk_heatmap/kuairand_b5_full_ep100

# Record source checksum so we can prove it was not modified.
md5sum "${SRC_CKPT}" | tee "${OUT}/source_checkpoint.md5"

# Resume from ep40, train +60 epochs (→ ep100), then QK heatmaps.
# Writes ONLY to OUT; SRC_CKPT is read-only.
python scripts/train_kuairand_hstu_b5_full.py \
  --output-dir "${OUT}" \
  --checkpoint "${SRC_CKPT}" \
  --resume \
  --max-users 1000 \
  --max-seq-len 200 \
  --max-items 80000 \
  --min-item-freq 5 \
  --prefixes-per-user 64 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 128 \
  --lr 3e-4 \
  --num-negatives 128 \
  --num-epochs 60 \
  --eval-every 5 \
  --save-every 10 \
  --n-probe 128 \
  --heatmap-size 64 \
  --num-sample-heatmaps 3 \
  --min-sample-len 40 \
  --max-sample-len 96 \
  --sparsity-stride 8 \
  --max-sparsity-rows 12000 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "=== source checkpoint still unchanged? ==="
md5sum -c "${OUT}/source_checkpoint.md5"

echo "done $(date)"
echo "plots:"
ls -la "${OUT}/plots/" | head -50
echo "metrics:"
python -c "import json; m=json.load(open('${OUT}/metrics.json')); print('eval', m.get('final_eval')); print('model', m.get('model'))"
