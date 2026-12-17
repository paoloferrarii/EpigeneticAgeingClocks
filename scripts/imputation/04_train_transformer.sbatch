#!/bin/bash
# Step 4: the 12 transformers, one array task per panel -> data/05_imputation/models/<ranking>..._d16/
# Usage: sbatch scripts/imputation/04_train_transformer.sbatch
#        sbatch --array=4 scripts/imputation/04_train_transformer.sbatch   (one task; resumes if stopped)
#SBATCH --job-name=imp-transformer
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
python -u 04_imputation/train.py --model transformer --run "$(transformer_name "$RANKING" "$K")" \
  --ranking "$RANKINGS_DIR/$RANKING.tsv" --k "${K}000" --runs-dir "$RUNS_DIR"
