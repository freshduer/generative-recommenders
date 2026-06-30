#!/bin/bash
#
# HSTU 公开数据集训练 SLURM 脚本（MovieLens / Amazon Books）
#
# 提交示例:
#   cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
#   bash scripts/link_data.sh
#   sbatch scripts/train_hstu.slurm
#
# 自定义数据集/配置:
#   sbatch --export=ALL,DATASET=ml-20m,GIN_CONFIG=configs/ml-20m/hstu-sampled-softmax-n128-final.gin,NUM_GPUS=2 scripts/train_hstu.slurm
#
#SBATCH --job-name=hstu_train
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/hstu_train_%j.out
#SBATCH --error=logs/hstu_train_%j.err

set -euo pipefail

# ── 可覆盖的环境变量 ───────────────────────────────────────────
DATASET="${DATASET:-ml-1m}"
GIN_CONFIG="${GIN_CONFIG:-configs/ml-1m/hstu-sampled-softmax-n128-final.gin}"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-12345}"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"

# ── conda ──────────────────────────────────────────────────────
__conda_setup="$('/home/comp/cswjyu/anaconda3/bin/conda' 'shell.bash' 'hook' 2>/dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    . "/home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh"
fi
unset __conda_setup

export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8

conda activate "${CONDA_ENV}"

cd "${REPO_ROOT}"
mkdir -p logs exps

echo "节点: $(hostname)"
echo "Python: $(which python)"
echo "Conda: ${CONDA_DEFAULT_ENV}"
echo "数据集: ${DATASET}"
echo "配置: ${GIN_CONFIG}"
echo "GPU 数: ${NUM_GPUS}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# ── 链接本地数据（不重复下载）──────────────────────────────────
bash scripts/link_data.sh

export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NUM_GPUS - 1)))
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

LOG_FILE="logs/${DATASET}_$(basename "${GIN_CONFIG}" .gin)_${SLURM_JOB_ID}.log"

echo "开始训练，日志: ${LOG_FILE}"
python main.py \
    --gin_config_file="${GIN_CONFIG}" \
    --master_port="${MASTER_PORT}" \
    2>&1 | tee "${LOG_FILE}"

echo "训练完成。TensorBoard: tensorboard --logdir exps/ --port 24001 --bind_all"
