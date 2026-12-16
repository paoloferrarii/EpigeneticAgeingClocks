#!/bin/bash
# Step 3: the 12 MLPs, one array task per panel -> data/05_imputation/models/mlp_<ranking>_<k>k/
# Usage: sbatch scripts/imputation/03_train_mlp.sbatch
#        sbatch --array=4 scripts/imputation/03_train_mlp.sbatch     (one task; resumes if stopped)
#SBATCH --job-name=imp-mlp
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source scripts/imputation/common.sh
panel_of "$SLURM_ARRAY_TASK_ID"
python -u 05_imputation/train.py --model mlp --run "$(mlp_name "$RANKING" "$K")" \
  --ranking "$RANKINGS_DIR/$RANKING.tsv" --k "${K}000" --runs-dir "$RUNS_DIR"
