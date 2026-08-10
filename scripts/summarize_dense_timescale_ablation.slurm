#!/bin/bash
#SBATCH --job-name=kr-dense-sum
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/kuairand_dense_timescale_summarize_%j.out
#SBATCH --error=logs/kuairand_dense_timescale_summarize_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders
source /home/comp/cswjyu/anaconda3/etc/profile.d/conda.sh
conda activate hstu_py310

OUT=results/dense_timescale_ablation/kuairand_v2
python scripts/summarize_dense_timescale_ablation.py --output-dir "${OUT}"
echo "done $(date)"
