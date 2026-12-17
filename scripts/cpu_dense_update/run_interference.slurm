#!/bin/bash
#SBATCH --job-name=cdu-interf
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --exclude=gpu11,gpu23,gpu24
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/cpu_dense_interf_%j.out
#SBATCH --error=logs/cpu_dense_interf_%j.out

# Default: any 4090 except down/V100 nodes. Override at submit time, e.g.
#   sbatch --partition=short --gres=gpu:1 --exclude= thisfile
# 32 cores: serve + disjoint rebuild. Layout from GPU NUMA + cpuset.

set -euo pipefail
ROOT=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders
cd "$ROOT"
mkdir -p logs

CLAIM=$ROOT/scripts/cpu_dense_update/.slurm_claim
if ! mkdir "$CLAIM" 2>/dev/null; then
  echo "another replica already claimed: $(cat "$CLAIM/job" 2>/dev/null || echo unknown); exiting"
  exit 0
fi
echo "$SLURM_JOB_ID" > "$CLAIM/job"
trap 'rm -rf "$CLAIM"' EXIT

source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
# Same interpreter that compiled cpu_kernels/*.so on gpu13.
export PATH=/home/comp/cswjyu/anaconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "host=$(hostname) job=$SLURM_JOB_ID cuda=${CUDA_VISIBLE_DEVICES:-} cpus=$SLURM_CPUS_PER_TASK date=$(date)"
nvidia-smi -L || true
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu,pcie.link.gen.current --format=csv || true
echo "Cpus_allowed_list=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
lscpu | grep -E 'Model name|NUMA node|CPU\(s\)' || true

BEST_GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
  | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 > best) {best=$2+0; idx=$1}} END {print idx}')
export CUDA_VISIBLE_DEVICES=$BEST_GPU
echo "pinned CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

cd "$ROOT/scripts/cpu_dense_update"
# .so files were built with -march=native on the login Xeon; gpu26 is EPYC.
rm -f cpu_kernels/cpp/*.so
python -u bench_interference.py --uva --device cuda:0 --seconds 8 --repeats 3 \
  --out interference_bench.json
python -u bench_interference.py --uva --device cuda:0 --suite followup --seconds 8 --repeats 3 \
  --out interference_followup.json
python -u profile_rebuild.py --iters 3
python summarize_interference.py
python summarize_interference.py --inp interference_followup.json --out interference_followup_summary.json
python "$ROOT/results/paper_figures/dense-method/cpu-dense-interference/plot.py"

echo "done $(date)"
ls -la "$ROOT/results/paper_figures/dense-method/cpu-dense-interference/"
