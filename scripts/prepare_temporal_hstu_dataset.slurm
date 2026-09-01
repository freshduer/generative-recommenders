#!/bin/bash
#SBATCH --job-name=temporal-anchor
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=logs/temporal_anchor_%x_%j.out
#SBATCH --error=logs/temporal_anchor_%x_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

: "${DATASET:?DATASET is required}"
ROOT="results/dense_timescale_ablation/multidataset/${DATASET}"
mkdir -p "${ROOT}/anchor"

case "${DATASET}" in
  ml-1m)
    DATA="/home/comp/cswjyu/data/ml-1m/ratings.dat"
    MAX_USERS=0
    MAX_ITEMS=3952
    MIN_FREQ=1
    ;;
  ml-20m)
    DATA="/home/comp/cswjyu/data/ml-20m/ratings.csv"
    MAX_USERS=10000
    MAX_ITEMS=30000
    MIN_FREQ=5
    ;;
  amazon-books)
    DATA="/home/comp/cswjyu/data/ratings_Books.csv"
    MAX_USERS=20000
    MAX_ITEMS=100000
    MIN_FREQ=5
    ;;
  kuairec)
    DATA="/home/comp/cswjyu/data/KuaiRec/KuaiRec 2.0/data/big_matrix.csv"
    MAX_USERS=0
    MAX_ITEMS=20000
    MIN_FREQ=1
    ;;
  recflow)
    DATA="/home/comp/cswjyu/data/RecFlow"
    MAX_USERS=0
    MAX_ITEMS=80000
    MIN_FREQ=5
    ;;
  *)
    echo "unknown DATASET=${DATASET}" >&2
    exit 2
    ;;
esac

echo "host=$(hostname) dataset=${DATASET} data=${DATA} date=$(date)"
python scripts/prepare_temporal_hstu_dataset.py \
  --dataset "${DATASET}" \
  --data-path "${DATA}" \
  --output-dir "${ROOT}/anchor" \
  --anchor-fraction 0.7 \
  --max-users "${MAX_USERS}" \
  --max-items "${MAX_ITEMS}" \
  --min-item-freq "${MIN_FREQ}" \
  --max-seq-len 200 \
  --prefixes-per-user 8 \
  --max-train-examples 120000 \
  --max-eval-examples 2000 \
  --batch-size 64 \
  --num-negatives 1024 \
  --num-epochs 12 \
  --device cuda:0
