#!/bin/bash
#SBATCH --job-name=kr-fill2048-ep20
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --nodelist=gpu19
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kuairand_fill2048_ep20_sidecar_%j.out
#SBATCH --error=logs/kuairand_fill2048_ep20_sidecar_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/freshness_sidecar/kuairand_fill2048_ep20_sidecar/plots
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

echo "host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES date=$(date)"
nvidia-smi -L || true
nvidia-smi || true

CKPT=results/attention_qk_heatmap/kuairand_b5_l2048/checkpoint_ep20.pt
OUT=results/freshness_sidecar/kuairand_fill2048_ep20_sidecar
echo "L2048 ep20 on idle 4090 (batch/n_probe reduced for 24GB)"
md5sum "${CKPT}"

# 24GB: smaller probe batch + train batch; still fill=2040 + sidecar
python scripts/run_kuairand_fill1024_sidecar.py \
  --checkpoint "${CKPT}" \
  --output-dir "${OUT}" \
  --expected-ckpt-md5 3c7cc299d620a7180e0db712594f2094 \
  --max-seq-len 2048 \
  --stream-len 2040 \
  --visit-len 20 \
  --n-visits 102 \
  --n-probe 16 \
  --min-probe-tokens 2100 \
  --prefixes-per-user 16 \
  --batch-size 1 \
  --num-negatives 1024 \
  --burn-in-steps 200 \
  --gap 40 \
  --epochs 40 \
  --hidden 256 \
  --device cuda:0

if [[ -f "${OUT}/plots/H_fill1024_sidecar_angle_ndcg_overlap.png" ]]; then
  mv -f "${OUT}/plots/H_fill1024_sidecar_angle_ndcg_overlap.png" \
        "${OUT}/plots/H_fill2048_ep20_sidecar_angle_ndcg_overlap.png"
fi
if [[ -f "${OUT}/plots/H_fill2048_ndcg_overlap.png" ]]; then
  mv -f "${OUT}/plots/H_fill2048_ndcg_overlap.png" \
        "${OUT}/plots/H_fill2048_ep20_baseline_ndcg_overlap.png"
fi

echo "done $(date)"
ls -la "${OUT}/" "${OUT}/plots/" || true
