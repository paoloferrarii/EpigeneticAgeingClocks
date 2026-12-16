#!/bin/bash
# One training, to submit in a loop (03 and 04 submit the whole set as job arrays).
# Usage: sbatch scripts/imputation/train_one.sbatch <mlp|d16|d32> <ranking> <25|50|100>
# Submitting the same arguments again resumes the run: never have two of them at the same time.
#SBATCH --job-name=imp-train
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source scripts/imputation/common.sh
MODEL="$1" RANKING="$2" K="$3"
case "$MODEL" in
  mlp) RUN="$(mlp_name "$RANKING" "$K")"; OPTIONS=(--model mlp) ;;
  d16) RUN="$(transformer_name "$RANKING" "$K" 16)"; OPTIONS=(--model transformer) ;;
  d32) RUN="$(transformer_name "$RANKING" "$K" 32)"; OPTIONS=(--model transformer --d 32 --heads 4) ;;
  *) echo "unknown model $MODEL: mlp, d16 or d32" >&2; exit 1 ;;
esac
python -u 05_imputation/train.py "${OPTIONS[@]}" --run "$RUN" \
  --ranking "$RANKINGS_DIR/$RANKING.tsv" --k "${K}000" --runs-dir "$RUNS_DIR"
