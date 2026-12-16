#!/bin/bash
# Step 4: the 27 transformers, one array task each -> data/05_imputation/models/<run>/
#    0-11   d=16 on the 12 panels (main results)
#   12-23   d=32 on the 12 panels (appendix)
#   24-26   ablations A, B, C of the d=16 model on mi_mrmr_diff_lam2.0, 50k CpGs (appendix)
# Usage: sbatch scripts/imputation/04_train_transformer.sbatch
#        sbatch --array=0-11 scripts/imputation/04_train_transformer.sbatch   (only some tasks)
# Submitting a task again resumes it from its last epoch.
#SBATCH --job-name=imp-transformer
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --array=0-26
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
source scripts/imputation/common.sh
i="$SLURM_ARRAY_TASK_ID"
if ((i < 12)); then
  panel_of "$i"
  RUN="$(transformer_name "$RANKING" "$K" 16)"
  OPTIONS=()                                # the defaults of config.TRANSFORMER_CONFIG
elif ((i < 24)); then
  panel_of "$((i - 12))"
  RUN="$(transformer_name "$RANKING" "$K" 32)"
  OPTIONS=(--d 32 --heads 4)
else
  RANKING=mi_mrmr_diff_lam2.0 K=50
  case "$i" in
    # batch 4 times larger: 4 times the epochs and the patience, for the same number of steps
    24) RUN=diag_A_opt; OPTIONS=(--batch 16 --lr 3e-4 --dropout 0 --epochs 48 --patience 12) ;;
    25) RUN=diag_B_d64; OPTIONS=(--d 64 --heads 4) ;;
    26) RUN=diag_C_g32; OPTIONS=(--group-size 32) ;;
    *) echo "no run for task $i" >&2; exit 1 ;;
  esac
fi
python -u 05_imputation/train.py --model transformer --run "$RUN" \
  --ranking "$RANKINGS_DIR/$RANKING.tsv" --k "${K}000" --runs-dir "$RUNS_DIR" "${OPTIONS[@]}"
