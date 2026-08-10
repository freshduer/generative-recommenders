#!/bin/bash
#SBATCH --job-name=kr-dense-ts
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/kuairand_dense_timescale_%A_%a.out
#SBATCH --error=logs/kuairand_dense_timescale_%A_%a.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/dense_timescale_ablation/kuairand_v2/plots

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

ARMS=(joint emb_only dual_lr periodic_dense freeze_all)
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]}"

CKPT=results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt
OUT=results/dense_timescale_ablation/kuairand_v2

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES arm=${ARM} date=$(date)"
nvidia-smi -L || true
echo "checkpoint md5 (pre-run):"
md5sum "${CKPT}"

# leave-one-group only on joint/emb_only (mechanism evidence; expensive deepcopy)
LEAVE_FLAG=()
if [[ "${ARM}" == "joint" || "${ARM}" == "emb_only" ]]; then
  LEAVE_FLAG=(--leave-one-group)
fi

python scripts/run_kuairand_dense_timescale_ablation.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --arms "${ARM}" \
  --max-users 1000 \
  --max-items 80000 \
  --min-item-freq 5 \
  --max-seq-len 200 \
  --visit-len 20 \
  --n-visits 10 \
  --n-probe 40 \
  --min-probe-tokens 201 \
  --prefixes-per-user 48 \
  --dim 50 \
  --n-blocks 5 \
  --dropout 0.2 \
  --batch-size 32 \
  --num-negatives 2048 \
  --softmax-temperature 0.05 \
  --emb-lr 1e-4 \
  --dense-lr 1e-5 \
  --weight-decay 1e-4 \
  --train-steps 2000 \
  --eval-every 200 \
  --dense-period 400 \
  --dense-active 20 \
  --mech-every 200 \
  --device cuda:0 \
  "${LEAVE_FLAG[@]}"

echo "checkpoint md5 (post-run):"
md5sum "${CKPT}"
echo "done arm=${ARM} $(date)"
ls -la "${OUT}/arm_${ARM}/" || true
