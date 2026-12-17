#!/bin/bash
#SBATCH --job-name=dm-cpuutil
#SBATCH --account=comp
#SBATCH --partition=short
#SBATCH --constraint=cpu_amd
#SBATCH --exclude=gpu27
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/dm_cpuutil_%j.out
#SBATCH --error=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/dm_cpuutil_%j.out

# Host CPU use of one GPU serving each dataset at its 30 ms-SLO max QPS.

set -euo pipefail
ROOT=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders
cd "$ROOT"
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
export PATH=/home/comp/cswjyu/anaconda3/bin:$PATH
export PYTHONUNBUFFERED=1
echo "host=$(hostname) job=$SLURM_JOB_ID cuda=${CUDA_VISIBLE_DEVICES:-} date=$(date)"
echo "Cpus_allowed_list=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
lscpu | grep -E 'Model name|NUMA node' || true

python -u scripts/dense_migration/replay_cpu_util.py --measure-s 90 \
  --out results/paper_figures/background_motivation/cpu-idle/replay.json
python -u results/paper_figures/background_motivation/cpu-idle/plot.py || true
echo "done $(date)"
