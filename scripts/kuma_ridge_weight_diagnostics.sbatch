#!/bin/bash
# Ridge primal/dual weight diagnostics + top-k ablation (cluster_hybrid 50k).
#   mkdir -p logs
#   sbatch scripts/kuma_ridge_weight_diagnostics.sbatch
#
#SBATCH --job-name=ridge-wdiag
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry}"
cd "$PROJECT_DIR"
mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"

export HF_HUB_CACHE="${HF_HUB_CACHE:-$PROJECT_DIR/data/clocks}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local}"
free -h | head -2

python -u 06_downstream/ridge_weight_diagnostics.py \
  --input-set tsv:data/feature_rankings_v2/cluster_hybrid_complete.tsv:50000 \
  --ablate-ks 10 100

echo "[job] done"
