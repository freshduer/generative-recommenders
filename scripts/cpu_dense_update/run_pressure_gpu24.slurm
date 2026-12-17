#!/bin/bash
#SBATCH --job-name=cdu-press24
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --nodelist=gpu24
#SBATCH --gres=gpu:v100s:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_pressure_%j.out
#SBATCH --error=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_pressure_%j.out

# gpu24 currently has idle V100s (index 2/3 empty). 24 leftover host cores.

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
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true
echo "Cpus_allowed_list=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
lscpu | grep -E 'Model name|NUMA node|CPU\(s\)' || true

BEST_GPU=$(python - <<'PY' || echo 0
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
best, best_free, found = 0, -1.0, False
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        continue
    idx, used, free = int(parts[0]), float(parts[1]), float(parts[2])
    score = free - used
    if (not found) or score > best_free:
        best, best_free, found = idx, score, True
print(best)
PY
)
export CUDA_VISIBLE_DEVICES=${BEST_GPU:-0}
echo "pinned CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

cd "$ROOT/scripts/cpu_dense_update"
HOST=$(hostname)
SLUG=$(python - <<'PY'
from topology import cpu_slug
print(cpu_slug())
PY
)
ARCH="$ROOT/scripts/cpu_dense_update/data/${HOST}_${SLUG}_pressure"
mkdir -p "$ARCH"
python -u probe_node.py --out-dir "$ARCH" || true
echo "archive=$ARCH"

python -u bench_interference.py --uva --device cuda:0 --suite pressure \
  --seconds 6 --repeats 2 \
  --out "$ARCH/interference_pressure.json" --archive-dir "$ARCH"

python "$ROOT/results/paper_figures/dense-method/plot_pressure.py" \
  "$ARCH/interference_pressure.json" || true

echo "done $(date)"
ls -la "$ARCH"
ls -la "$ROOT/results/paper_figures/dense-method/figs/fig_pressure_sweep."* || true
