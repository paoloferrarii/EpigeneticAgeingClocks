#!/bin/bash
# Disease AgeAccel on GSE42861 after ridge reconstruction (Kuma L40S).
# Submit from kuma2:
#   sbatch scripts/kuma_disease_after_recon.sbatch
#
#SBATCH --job-name=dis-recon
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=46G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry}"
cd "$PROJECT_DIR"
mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$PROJECT_DIR/data/clocks}"

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local}"
free -h | head -2

python -u 06_downstream/run_disease_after_recon.py \
  --input-set tsv:data/feature_rankings_v2/cluster_hybrid_complete.tsv:50000

echo "[job] done"
