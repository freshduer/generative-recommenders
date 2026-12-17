#!/bin/bash
#SBATCH --job-name=cdu-ccd-util
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --constraint=cpu_amd
#SBATCH --exclude=gpu27
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=88
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_ccd_util_%j.out
#SBATCH --error=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_ccd_util_%j.out

# Motivation data on EPYC + A100:
#   util : serve-only load sweep -> host cores one GPU's serve process uses
#   ccd  : rebuild cores swept per placement (serve cores / SMT / same CCD /
#          other CCD / other socket) -> serve latency breakdown

set -euo pipefail
ROOT=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders
cd "$ROOT"
mkdir -p logs
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
export PATH=/home/comp/cswjyu/anaconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/scripts/cpu_dense_update:${PYTHONPATH:-}"

echo "host=$(hostname) job=$SLURM_JOB_ID cuda=${CUDA_VISIBLE_DEVICES:-} cpus=$SLURM_CPUS_PER_TASK date=$(date)"
nvidia-smi -L || true
nvidia-smi topo -m || true
echo "Cpus_allowed_list=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
lscpu | grep -E 'Model name|NUMA node|CPU\(s\)' || true

cd "$ROOT/scripts/cpu_dense_update"
HOST=$(hostname)
SLUG=$(python - <<'PY'
from topology import cpu_slug
print(cpu_slug())
PY
)
# CDU_SERVE_NUMA=auto puts serve on the socket where this job owns the most
# cores (useful when the GPU's own socket is shared with another job).
ARCH="$ROOT/scripts/cpu_dense_update/data/${HOST}_${SLUG}_ccd${CDU_TAG:+_$CDU_TAG}"
SUITES=${CDU_SUITES:-"util ccd"}
mkdir -p "$ARCH"
python -u probe_node.py --out-dir "$ARCH" || true
echo "archive=$ARCH suites=$SUITES serve_numa=${CDU_SERVE_NUMA:-gpu}"

if [[ " $SUITES " == *" util "* ]]; then
  python -u bench_interference.py --uva --device cuda:0 --suite util \
    --seconds 6 --repeats 3 \
    --out "$ARCH/serve_util.json" --archive-dir "$ARCH"
fi

if [[ " $SUITES " == *" ccd "* ]]; then
  python -u bench_interference.py --uva --device cuda:0 --suite ccd \
    --seconds 6 --repeats 3 --qps 200 \
    --out "$ARCH/interference_ccd.json" --archive-dir "$ARCH"
fi

echo "done $(date)"
ls -la "$ARCH"
