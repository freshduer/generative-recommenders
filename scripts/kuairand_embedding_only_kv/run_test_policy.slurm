#!/bin/bash
#SBATCH --job-name=kr-emb-policy
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --array=0-7%4
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/kuairand_embedding_policy_%A_%a.out
#SBATCH --error=logs/kuairand_embedding_policy_%A_%a.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs results/kuairand_embedding_only_kv
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED="${SEED:-20260815}"
ANCHOR_DIR="${ANCHOR_DIR:-results/kuairand_stale_kv/anchor_l1024_seed20260814}"
RUN_ROOT="${RUN_ROOT:-results/kuairand_embedding_only_kv/l1024_april_hstu_seed${SEED}}"
CALIBRATION_DIR="${CALIBRATION_DIR:-${RUN_ROOT}/calibration}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

mapfile -t QUANTILES < <(
  python -c "import json; q=json.load(open('${CALIBRATION_DIR}/calibration_report.json'))['sidecars']['staleness_monitor']['score_quantiles']; print(q['0.5']); print(q['0.75']); print(q['0.9'])"
)

POLICY_ARGS=()
case "${TASK_ID}" in
  0) POLICY_ARGS=(--policy never) ;;
  1) POLICY_ARGS=(--policy periodic --periodic-cohorts 1) ;;
  2) POLICY_ARGS=(--policy periodic --periodic-cohorts 2) ;;
  3) POLICY_ARGS=(--policy periodic --periodic-cohorts 4) ;;
  4) POLICY_ARGS=(--policy periodic --periodic-cohorts 8) ;;
  5) POLICY_ARGS=(--policy threshold --staleness-threshold "${QUANTILES[0]}") ;;
  6) POLICY_ARGS=(--policy threshold --staleness-threshold "${QUANTILES[1]}") ;;
  7) POLICY_ARGS=(--policy threshold --staleness-threshold "${QUANTILES[2]}") ;;
  *) echo "unexpected task id ${TASK_ID}" >&2; exit 2 ;;
esac

python scripts/kuairand_embedding_only_kv/run_experiment.py \
  --stage test \
  --manifest "${ANCHOR_DIR}/temporal_manifest.json" \
  --checkpoint "${ANCHOR_DIR}/checkpoint_best.pt" \
  --calibration-state "${CALIBRATION_DIR}/calibration_state.pt" \
  --output-dir "${RUN_ROOT}/policy_${TASK_ID}" \
  --seed "${SEED}" \
  --prefill-len 128 \
  --cohort-size 10 \
  --calibration-observations 32 \
  --test-observations 64 \
  --n-probe 128 \
  --candidate-count 1000 \
  --update-every 256 \
  --train-batch-size 8 \
  --emb-lr 1e-4 \
  --weight-decay 0 \
  --dense-lr 0 \
  --benchmark-repeats 20 \
  "${POLICY_ARGS[@]}" \
  --device cuda:0
