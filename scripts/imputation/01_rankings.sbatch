#!/bin/bash
# Step 1: the four rankings, down to 100,000 CpGs -> data/05_imputation/rankings/
# Usage: sbatch scripts/imputation/01_rankings.sbatch
#SBATCH --job-name=imp-rankings
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source scripts/imputation/common.sh
python -u 05_imputation/feature_selection/run_rankings.py --out-dir "$RANKINGS_DIR" "$@"
