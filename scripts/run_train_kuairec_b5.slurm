#!/bin/bash
#SBATCH --job-name=kuairec-full
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/kuairec_b5_fullseq_%j.out
#SBATCH --error=logs/kuairec_b5_fullseq_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/attention_qk_heatmap/kuairec_b5_fullseq

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
nvidia-smi || true

OUT=results/attention_qk_heatmap/kuairec_b5_fullseq
DATA="/home/comp/cswjyu/data/KuaiRec/KuaiRec 2.0/data/big_matrix.csv"

# MovieLens-style KuaiRec:
#   - ALL users (--max-users 0)
#   - NO sequence truncation (--max-seq-len-cap 0)
#   - one sequence / user, leave-last-out
#   - ML-like lr/wd; large sampled-softmax for sharper full-catalog HR
#   - dynamic per-batch padding (see train script)
# Does NOT touch kuairand_* or old kuairec_b5/
rm -f "${OUT}/train_log.jsonl" "${OUT}/best_summary.json" "${OUT}/metrics.json"

python scripts/train_kuairec_hstu_b5.py \
  --log-paths "${DATA}" \
  --output-dir "${OUT}" \
  --max-users 0 \
  --max-seq-len-cap 0 \
  --heatmap-seq-len 200 \
  --max-items 20000 \
  --min-item-freq 1 \
  --watch-ratio-threshold 1.0 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 4 \
  --lr 1e-3 \
  --weight-decay 0.0 \
  --num-negatives 2048 \
  --softmax-temperature 0.05 \
  --num-epochs 101 \
  --eval-every 5 \
  --save-every 10 \
  --early-stop-patience 6 \
  --eval-sampled-negatives 999 \
  --n-probe 64 \
  --eval-batch-size 2 \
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
ls -la "${OUT}/plots/" | head -40 || true
echo "metrics:"
python -c "import json; m=json.load(open('${OUT}/metrics.json')); print('eval', m.get('final_eval')); print('max_seq', m.get('max_seq_len')); print(open('${OUT}/best_summary.json').read())"
md5sum "${OUT}/checkpoint_best.pt" || true
