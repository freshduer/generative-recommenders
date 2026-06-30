#!/bin/bash
#
# 单个 KV 变体训练（101 epoch），可并行提交到不同 GPU 节点
#
# 由 submit_kv_variants_parallel.sh 并行提交（推荐），或手动：
#   sbatch --job-name=kv_rope --export=ALL,VARIANT=rope,GIN_CONFIG=configs/ml-1m/hstu-ropekv-final.gin,MASTER_PORT=12402 \
#     scripts/kv_variant_single.slurm
#
# 串行版（慢）: sbatch scripts/kv_variants_train.slurm
#
#SBATCH --job-name=kv_var
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/kv_variant_%x_%j.out
#SBATCH --error=logs/kv_variant_%x_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
RESULTS_DIR="${REPO_ROOT}/results/kv_variants"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"

VARIANT="${VARIANT:?VARIANT required (baseline|itemkv|rope|delta_k|strong_bias)}"
GIN_CONFIG="${GIN_CONFIG:?GIN_CONFIG required}"
MASTER_PORT="${MASTER_PORT:-12400}"
RUN_TAG="${RUN_TAG:-local}"

__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
fi
unset __conda_setup
conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs "${RESULTS_DIR}"

LOG="${RESULTS_DIR}/train_${VARIANT}_${RUN_TAG}.log"
AUX_LOG="${RESULTS_DIR}/train_${VARIANT}.log"

NUM_GPUS="${NUM_GPUS:-1}"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NUM_GPUS - 1)))
export NUM_GPUS
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1

echo "============================================================" | tee -a "${LOG}"
echo " KV Variant: ${VARIANT}  Job: ${SLURM_JOB_ID:-local}" | tee -a "${LOG}"
echo " Host: $(hostname)  Node: ${SLURMD_NODENAME:-?}  $(date -Iseconds)" | tee -a "${LOG}"
echo " GIN: ${GIN_CONFIG}  port=${MASTER_PORT}  RUN_TAG=${RUN_TAG}" | tee -a "${LOG}"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}  NUM_GPUS=${NUM_GPUS}" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
nvidia-smi --query-gpu=index,name --format=csv,noheader 2>&1 | tee -a "${LOG}" || true

bash scripts/link_data.sh 2>&1 | tee -a "${LOG}"

# 避免 exec>tee 与 python|tee 嵌套导致 stdout 管道死锁
python main.py \
    --gin_config_file="${GIN_CONFIG}" \
    --master_port="${MASTER_PORT}" \
    2>&1 | tee -a "${LOG}" "${AUX_LOG}"

echo "完成: ${VARIANT} on $(hostname)"
