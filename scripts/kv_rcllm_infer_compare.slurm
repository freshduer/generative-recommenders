#!/bin/bash
# RcLLM 推理精度对比：baseline full vs rcllm full vs rcllm global-KV table
#SBATCH --job-name=rcllm_cmp
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rcllm_infer_compare_%j.out
#SBATCH --error=logs/rcllm_infer_compare_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
RUN_TAG="${RUN_TAG:-local}"

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then eval "$__conda_setup"; else . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"; fi
unset __conda_setup
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs results/rcllm_ab
bash scripts/link_data.sh

NUM_GPUS=1
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NUM_GPUS - 1)))
export NUM_GPUS
export PYTHONUNBUFFERED=1

RCLLM_GIN="${RCLLM_GIN:-configs/ml-1m/hstu-rcllm-alllayers-final.gin}"
RCLLM_CKPT_HINT="${RCLLM_CKPT_HINT:-itemkv-alllayers}"

python scripts/kv_cache/compare_rcllm_inference.py \
    --results-dir "results/rcllm_ab/${RUN_TAG}" \
    --rcllm-gin "${RCLLM_GIN}" \
    --rcllm-ckpt-hint "${RCLLM_CKPT_HINT}" \
    --job-id "${SLURM_JOB_ID:-local}"

echo "报告: results/rcllm_ab/${RUN_TAG}/INFERENCE_ACCURACY_COMPARISON.md"
