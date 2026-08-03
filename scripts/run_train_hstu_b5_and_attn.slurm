#!/bin/bash
#SBATCH --job-name=hstu-b5-attn
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/hstu_b5_train_attn_%j.out
#SBATCH --error=logs/hstu_b5_train_attn_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/b5

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

GIN=configs/ml-1m/hstu-b5-sampled-softmax-n128.gin
MASTER_PORT=$((12345 + SLURM_JOB_ID % 1000))

echo "=== [1/2] Train 5-layer HSTU ==="
python main.py --gin_config_file="${GIN}" --master_port="${MASTER_PORT}"

echo "=== locating latest b5 checkpoint ==="
CKPT=$(ls -1t ckpts/ml-1m-l200/HSTU-b5-*_ep* 2>/dev/null | head -1 || true)
if [[ -z "${CKPT}" ]]; then
  echo "ERROR: no HSTU-b5 checkpoint found under ckpts/ml-1m-l200/"
  ls -la ckpts/ml-1m-l200/ | tail -30
  exit 1
fi
echo "Using checkpoint: ${CKPT}"

echo "=== [2/2] Attention QK heatmap + sparsity (Blues colormap) ==="
python scripts/measure_attention_qk_sparsity.py \
  --gin "${GIN}" \
  --checkpoint "${CKPT}" \
  --output-dir results/attention_qk_heatmap/b5 \
  --max-batches 15 \
  --batch-size 32 \
  --heatmap-size 64 \
  --num-sample-heatmaps 3 \
  --min-sample-len 40 \
  --layers 0 1 2 3 4 \
  --device cuda:0

echo "done $(date)"
echo "plots: results/attention_qk_heatmap/b5/plots/"
