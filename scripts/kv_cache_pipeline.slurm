#!/bin/bash
#
# HSTU KV Cache 研究 Pipeline（Phase 0 → 1 → 2）
#
# 提交:
#   cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
#   sbatch scripts/kv_cache_pipeline.slurm
#
#SBATCH --job-name=kv_cache_pipeline
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/kv_cache_pipeline_%j.out
#SBATCH --error=logs/kv_cache_pipeline_%j.err

set -euo pipefail

REPO_ROOT="/home/comp/cswjyu/orion-yuwenjun/generative-recommenders"
RESULTS_DIR="${REPO_ROOT}/results/kv_cache_pipeline"
CONDA_ENV="${CONDA_ENV:-hstu_py310}"
MASTER_PORT="${MASTER_PORT:-12345}"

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
mkdir -p logs "${RESULTS_DIR}"

RUN_LOG="${RESULTS_DIR}/run_${SLURM_JOB_ID:-local}.log"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "============================================================"
echo " KV Cache Pipeline — Job ${SLURM_JOB_ID:-local}"
echo " Host: $(hostname)  Time: $(date -Iseconds)"
echo " Python: $(which python)  Env: ${CONDA_DEFAULT_ENV}"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# ── Phase 0: Training smoke ───────────────────────────────────
echo ""
echo "==================== PHASE 0: HSTU Training Smoke ===================="
PHASE0_START=$(date +%s)

bash scripts/link_data.sh

if [[ ! -f tmp/ml-1m/sasrec_format.csv ]] || [[ ! -f tmp/processed/ml-1m/movies.csv ]]; then
    echo "ERROR: 数据文件缺失。请先确认 ~/data 已链接："
    echo "  tmp/ml-1m/sasrec_format.csv"
    echo "  tmp/processed/ml-1m/movies.csv"
    exit 1
fi

PHASE0_LOG="${RESULTS_DIR}/phase0_train.log"
CUDA_VISIBLE_DEVICES=0 python main.py \
    --gin_config_file=configs/ml-1m/hstu-smoke.gin \
    --master_port="${MASTER_PORT}" \
    2>&1 | tee "${PHASE0_LOG}"

PHASE0_ELAPSED=$(( $(date +%s) - PHASE0_START ))
python scripts/kv_cache/collect_phase0_report.py \
    --log "${PHASE0_LOG}" \
    --output "${RESULTS_DIR}/phase0_report.json" \
    --start-ts "${PHASE0_START}" \
    --elapsed "${PHASE0_ELAPSED}" \
    --status pass

echo "==================== PHASE 0 DONE (${PHASE0_ELAPSED}s) ===================="

# ── Phase 1: KV cache parity ──────────────────────────────────
echo ""
echo "==================== PHASE 1: KV Cache Parity ===================="
python scripts/kv_cache/test_kv_cache_parity.py \
    --output "${RESULTS_DIR}/phase1_parity.json" \
    2>&1 | tee "${RESULTS_DIR}/phase1_parity.log"

echo "==================== PHASE 1 DONE ===================="

# ── Phase 2: Position sensitivity ─────────────────────────────
echo ""
echo "==================== PHASE 2: Position Sensitivity ===================="
python scripts/kv_cache/measure_position_sensitivity.py \
    --output "${RESULTS_DIR}/phase2_position_sensitivity.json" \
    --plot "${RESULTS_DIR}/phase2_position_sensitivity.png" \
    2>&1 | tee "${RESULTS_DIR}/phase2_position_sensitivity.log"

echo "==================== PHASE 2 DONE ===================="

# ── Summary ───────────────────────────────────────────────────
echo ""
echo "==================== Generating SUMMARY.md ===================="
python scripts/kv_cache/generate_summary.py \
    --results-dir "${RESULTS_DIR}" \
    --job-id "${SLURM_JOB_ID:-local}" \
    --output "${RESULTS_DIR}/SUMMARY.md"

echo ""
echo "Pipeline 完成。结果目录: ${RESULTS_DIR}"
echo "  cat ${RESULTS_DIR}/SUMMARY.md"
