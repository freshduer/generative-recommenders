#!/bin/bash
#SBATCH --job-name=krec-truekv
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kuairec_true_kv_stationary_%j.out
#SBATCH --error=logs/kuairec_true_kv_stationary_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairec_true_kv_stationary/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=results/attention_qk_heatmap/kuairec_b5_fullseq/checkpoint_best.pt
OUT=results/freshness_sidecar/kuairec_true_kv_stationary
DATA="/home/comp/cswjyu/data/KuaiRec/KuaiRec 2.0/data/big_matrix.csv"

if [[ ! -f "${CKPT}" ]]; then
  echo "ERROR: checkpoint missing: ${CKPT}"
  echo "Train first with scripts/run_train_kuairec_b5.slurm"
  exit 1
fi

echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"
echo "train setup:"
python -c "import json; s=json.load(open('results/attention_qk_heatmap/kuairec_b5_fullseq/setup.json')); print('max_seq', s['meta'].get('max_seq_len'), 'items', s['meta'].get('num_items'), 'users', s['meta'].get('n_users_used'))"

python scripts/run_kuairec_true_kv_stationary.py \
  --log-paths "${DATA}" \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --max-users 0 \
  --max-items 20000 \
  --min-item-freq 1 \
  --max-seq-len 200 \
  --model-max-seq-len 0 \
  --visit-len 40 \
  --n-visits 5 \
  --n-probe 40 \
  --min-probe-tokens 201 \
  --prefixes-per-user 1 \
  --watch-ratio-threshold 1.0 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 32 \
  --num-negatives 2048 \
  --softmax-temperature 0.05 \
  --emb-lr 1e-4 \
  --weight-decay 0.0 \
  --burn-in-steps 1000 \
  --gap 400 \
  --rebuild-every 2 \
  --expected-ckpt-md5 "" \
  --device cuda:0

echo "checkpoint md5 (post-run):"
md5sum "${CKPT}"

echo "done $(date)"
ls -la "${OUT}/" || true
ls -la "${OUT}/plots/" || true
