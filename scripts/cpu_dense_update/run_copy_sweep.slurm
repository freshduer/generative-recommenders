#!/bin/bash
#SBATCH --job-name=cdu-h2d
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --constraint=cpu_amd
#SBATCH --exclude=gpu27
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --output=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_copy_%j.out
#SBATCH --error=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_copy_%j.out

# Green KV H2D vs serve, scaled to 2×9684X 8-GPU leftover (~248 users/s node).
# slot-pages 32 so slotted can actually push hundreds of users/s at 200 QPS.

set -euo pipefail
ROOT=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders
cd "$ROOT"
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
export PATH=/home/comp/cswjyu/anaconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/scripts/cpu_dense_update:${PYTHONPATH:-}"

echo "host=$(hostname) job=$SLURM_JOB_ID cuda=${CUDA_VISIBLE_DEVICES:-} date=$(date)"
cd "$ROOT/scripts/cpu_dense_update"
HOST=$(hostname)
SLUG=$(python - <<'PY'
from topology import cpu_slug
print(cpu_slug())
PY
)
ARCH="$ROOT/scripts/cpu_dense_update/data/${HOST}_${SLUG}_copy"
mkdir -p "$ARCH"
python -u probe_node.py --out-dir "$ARCH" || true

python -u bench_interference.py --uva --device cuda:0 --suite copy \
  --seconds 6 --repeats 3 --qps 200 --slot-pages 32 \
  --out "$ARCH/interference_copy.json" --archive-dir "$ARCH"

python "$ROOT/results/paper_figures/background_motivation/h2d-contention/build_data.py" \
  "$ARCH/interference_copy.json"
python "$ROOT/results/paper_figures/background_motivation/h2d-contention/plot.py"
echo "done $(date)"
