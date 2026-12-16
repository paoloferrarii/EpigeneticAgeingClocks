#!/bin/bash
# Cluster-agnostic SLURM worker for the imputer training (Kuma or Izar).
# Submit via: bash scripts/submit_feature_selection.sh --script scripts/imputation_train.sbatch \
#             --name imp-50k-cluster --mem 64G --time 24:00:00 -- \
#             --model transformer --run imp_50k_cluster --ranking <path.tsv> --k 50000 --amp-dtype auto
#SBATCH --job-name=imp-train
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

python -u 05_imputation/train.py "$@"
