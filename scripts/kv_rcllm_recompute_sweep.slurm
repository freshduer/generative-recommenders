#!/bin/bash
# RcLLM selective-recompute ratio sweep + plots
#SBATCH --job-name=rcllm_rcmp
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/rcllm_recompute_sweep_%j.out
#SBATCH --error=logs/rcllm_recompute_sweep_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
RUN_TAG="${RUN_TAG:-local}"
RESULTS_DIR="${RESULTS_DIR:-results/rcllm_recompute_sweep/${RUN_TAG}}"

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then eval "$__conda_setup"; else . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"; fi
unset __conda_setup
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs "${RESULTS_DIR}"
bash scripts/link_data.sh

export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1
export PYTHONUNBUFFERED=1

RCLLM_GIN="${RCLLM_GIN:-configs/ml-1m/hstu-rope-alllayers-final.gin}"
RCLLM_CKPT_HINT="${RCLLM_CKPT_HINT:-rope-alllayers}"
RECOMPUTE_RATIOS="${RECOMPUTE_RATIOS:-0,0.1,0.2,0.3,0.5,1.0}"
VARIANT_LABEL="${VARIANT_LABEL:-}"

python scripts/kv_cache/compare_rcllm_recompute_sweep.py \
    --results-dir "${RESULTS_DIR}" \
    --rcllm-gin "${RCLLM_GIN}" \
    --rcllm-ckpt-hint "${RCLLM_CKPT_HINT}" \
    --recompute-ratios "${RECOMPUTE_RATIOS}" \
    --variant-label "${VARIANT_LABEL}" \
    --job-id "${SLURM_JOB_ID:-local}"

python scripts/kv_cache/plot_rcllm_recompute_sweep.py "${RESULTS_DIR}"

echo "Done: ${RESULTS_DIR}/plots/"
