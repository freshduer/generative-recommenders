#!/bin/bash
#SBATCH --job-name=ml-truekv-dual
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ml1m_true_kv_trainer_serving_v20x10_%j.out
#SBATCH --error=logs/ml1m_true_kv_trainer_serving_v20x10_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/ml1m_true_kv_trainer_serving_v20x10/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true

CKPT=ckpts/ml-1m-l200/HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100
OUT=results/freshness_sidecar/ml1m_true_kv_trainer_serving_v20x10

echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"

python scripts/run_ml1m_true_kv_trainer_serving.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --seq-csv tmp/ml-1m/sasrec_format.csv \
  --max-users 0 \
  --max-items 3952 \
  --max-seq-len 200 \
  --visit-len 20 \
  --n-visits 10 \
  --n-probe 40 \
  --min-probe-tokens 201 \
  --prefixes-per-user 16 \
  --batch-size 64 \
  --num-negatives 128 \
  --emb-lr 1e-4 \
  --dense-lr 1e-5 \
  --weight-decay 0.0 \
  --burn-in-steps 1000 \
  --gap 400 \
  --rebuild-every 2 \
  --sanity-cos-threshold 0.995 \
  --device cuda:0

echo "checkpoint md5 (post-run):"
md5sum "${CKPT}"
echo "done $(date)"
ls -la "${OUT}/" "${OUT}/plots/" || true
