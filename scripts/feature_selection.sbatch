#!/bin/bash
# Cluster-agnostic SLURM worker for CpG feature selection (submit via submit_feature_selection.sh
# or directly with sbatch -A cs-433 -p <part> -q <qos> --gres=gpu:1 --cpus-per-task=8 --mem=128G ...).
#SBATCH --job-name=cpg-featsel
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local} cpus=${SLURM_CPUS_PER_TASK:-8}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "[job] no GPU detected"

python -u 05_imputation/feature_selection/run_all.py --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
