#!/bin/bash
#SBATCH --job-name=cdu-paper
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --exclude=gpu11,gpu23,gpu24
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_paper_%j.out
#SBATCH --error=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders/logs/cpu_dense_paper_%j.out

# Override at submit time, e.g.
#   sbatch --partition=short --gres=gpu:a100:1 --cpus-per-task=64 --exclusive thisfile

set -euo pipefail
ROOT=/home/comp/cswjyu/orion-yuwenjun/generative-recommenders
cd "$ROOT"
mkdir -p logs
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
export PATH=/home/comp/cswjyu/anaconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "host=$(hostname) job=$SLURM_JOB_ID cuda=${CUDA_VISIBLE_DEVICES:-} cpus=$SLURM_CPUS_PER_TASK date=$(date)"
nvidia-smi -L || true
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv || true
echo "Cpus_allowed_list=$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"
lscpu | grep -E 'Model name|NUMA node|CPU\(s\)' || true

export PYTHONPATH="$ROOT/scripts/cpu_dense_update:${PYTHONPATH:-}"
BEST_GPU=$(python - <<'PY' || echo 0
import subprocess
from topology import allowed_cpus, gpu_numa, numa_cpus
allowed = set(allowed_cpus())
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,pcie.link.gen.current", "--format=csv,noheader,nounits"],
    text=True,
)
best, best_score = 0, -1e18
found = False
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        continue
    idx, used, free = int(parts[0]), float(parts[1]), float(parts[2])
    try:
        pcie = int("".join(ch for ch in parts[3] if ch.isdigit()) or "0")
    except (IndexError, ValueError):
        pcie = 0
    node = gpu_numa(idx)
    local = [c for c in numa_cpus(node if node is not None else 0) if c in allowed]
    if used > 1024:
        score = -used
    else:
        score = free + (20000 if local else 0) + (50000 if pcie >= 4 else 0)
    if (not found) or score > best_score:
        best, best_score, found = idx, score, True
print(best)
PY
)
export CUDA_VISIBLE_DEVICES=${BEST_GPU:-0}
echo "pinned CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SKIP_MAIN=${SKIP_MAIN:-0} SKIP_FOLLOWUP=${SKIP_FOLLOWUP:-0}"

cd "$ROOT/scripts/cpu_dense_update"
# Do not delete cpu_kernels/cpp/*.so — two nodes share this tree.

HOST=$(hostname)
SLUG=$(python - <<'PY'
from topology import cpu_slug
print(cpu_slug())
PY
)
if [[ -n "${ARCH_NAME:-}" ]]; then
  ARCH="$ROOT/scripts/cpu_dense_update/data/${ARCH_NAME}"
else
  ARCH="$ROOT/scripts/cpu_dense_update/data/${HOST}_${SLUG}"
fi
mkdir -p "$ARCH"
python -u probe_node.py --out-dir "$ARCH" || true
echo "archive=$ARCH"

if [[ "${SKIP_MAIN:-0}" != "1" ]]; then
  python -u bench_interference.py --uva --device cuda:0 --seconds 8 --repeats 3 \
    --kv-swapin-frac 0.15 \
    --out "$ARCH/interference_bench.json" --archive-dir "$ARCH"
fi
if [[ "${SKIP_FOLLOWUP:-0}" != "1" ]]; then
  python -u bench_interference.py --uva --device cuda:0 --suite followup --seconds 8 --repeats 3 \
    --kv-swapin-frac 0.15 \
    --out "$ARCH/interference_followup.json" --archive-dir "$ARCH"
fi

CPUS=$(python - <<'PY'
from topology import physical_gpu_index, rebuild_layout
lay = rebuild_layout(physical_gpu_index(0), n_serve=4)
print(lay["disjoint"]["cpus"] or lay["other_ccd"] or "0")
PY
)
python -u profile_rebuild.py --cpus "$CPUS" --threads 1,2,4,8,16 --iters 3 \
  --out "$ARCH/rebuild_profile.json"
python -u measure_host_idle.py --device cuda:0 --out "$ARCH/host_idle.json"
python -u bench_aimd.py --device cuda:0 --out "$ARCH/aimd.json"
if [[ -f "$ARCH/interference_bench.json" ]]; then
  python -u summarize_interference.py --inp "$ARCH/interference_bench.json" --out "$ARCH/interference_summary.json"
fi
if [[ -f "$ARCH/interference_followup.json" ]]; then
  python -u summarize_interference.py --inp "$ARCH/interference_followup.json" --out "$ARCH/interference_followup_summary.json"
fi
if [[ -f "$ARCH/rebuild_profile.json" ]]; then
  python -u fit_measured_cost.py --profile "$ARCH/rebuild_profile.json" --out "$ARCH/measured_cost.json" || true
fi
python "$ROOT/results/paper_figures/dense-method/challenge1-interference/plot.py" || true
python "$ROOT/results/paper_figures/dense-method/challenge2-budget-scale/plot.py" || true

echo "done $(date)"
ls -la "$ARCH"
