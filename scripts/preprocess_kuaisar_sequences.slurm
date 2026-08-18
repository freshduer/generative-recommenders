#!/bin/bash
#SBATCH --job-name=kuaisar-prep
#SBATCH --partition=long
#SBATCH --account=comp
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/kuaisar_preprocess_%j.out
#SBATCH --error=logs/kuaisar_preprocess_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
mkdir -p logs tmp/kuaisar_hstu
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310
export PYTHONUNBUFFERED=1
echo "host=$(hostname) date=$(date)"
python scripts/preprocess_kuaisar_sequences.py \
  --zip-path /home/comp/cswjyu/data/KuaiSAR_v2.zip \
  --output-dir tmp/kuaisar_hstu \
  --max-users 8000 \
  --max-items 80000 \
  --min-item-freq 5
echo "done $(date)"
cat tmp/kuaisar_hstu/summary.json
