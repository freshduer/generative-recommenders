#!/bin/bash
#SBATCH --job-name=temporal-submit
#SBATCH --partition=short
#SBATCH --account=comp
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/temporal_submit_%j.out
#SBATCH --error=logs/temporal_submit_%j.err

set -euo pipefail
cd /home/comp/cswjyu/orion-yuwenjun/generative-recommenders

for DATASET in ml-20m amazon-books kuairec; do
  JOB=$(sbatch --parsable \
    --partition=long \
    --gres=gpu:rtx4090:2 \
    --export=ALL,DATASET="${DATASET}" \
    scripts/run_generic_temporal_all_policies.slurm)
  echo "${DATASET}: all_policies=${JOB}"
done
