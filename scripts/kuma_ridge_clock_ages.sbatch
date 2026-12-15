#!/bin/bash
# Lean ridge → clock ages on Kuma L40S (needs lots of RAM: EWAS matrix ~11 GB).
# Submit from kuma login (not on a compute node):
#   mkdir -p logs
#   sbatch scripts/kuma_ridge_clock_ages.sbatch
#
#SBATCH --job-name=ridge-clock
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
# l40s limits: max 8 cores/GPU, MaxMemPerCPU ~5900 MB
# → with 1 GPU: at most ~47G RAM (8 * 5900)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=46G
#SBATCH --time=08:00:00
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

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local} mem=${SLURM_MEM_PER_NODE:-?}MB"
free -h | head -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

F=data/feature_rankings_v2
W=06_downstream/run_ridge_clock_ages_lean.py
OUT=data/05_imputation/runs/_clock_ages_summary

run_one() {
  local spec="$1"
  local tag
  if [[ "$spec" == tsv:* ]]; then
    # tsv:path/to/ranking.tsv:50000 → ranking stem
    local rest="${spec#tsv:}"
    local path="${rest%%:*}"
    tag="$(basename "$path" .tsv)"
  else
    tag="$spec"
  fi
  local csv="$OUT/ridge_${tag}/eval_ewas_test.csv"
  if [[ -f "$csv" ]]; then
    echo "[skip] already have $csv"
    return 0
  fi
  echo "===== lean ridge ${tag} ====="
  python -u "$W" --input-set "$spec"
}

run_one "tsv:$F/cluster_hybrid_complete.tsv:50000"
run_one "tsv:$F/mi_mrmr_diff_lam2.0.tsv:50000"
run_one "tsv:$F/svd_qr.tsv:50000"
run_one "tsv:$F/variance_na20.tsv:50000"
run_one "top50k"

echo "[job] done"
