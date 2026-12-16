#!/bin/bash
# Step 5: test evaluation of the 12 MLPs and the 24 transformers -> results/imputation/
# The ablations are compared on validation only, with the log.tsv of their training.
# Usage: sbatch scripts/imputation/05_evaluate.sbatch
#        sbatch scripts/imputation/05_evaluate.sbatch --runs <run> ... --out-dir <dir>
#SBATCH --job-name=imp-evaluate
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source scripts/imputation/common.sh
if (($#)); then                             # runs chosen from the command line
  python -u 05_imputation/evaluate.py "$@"
  exit
fi

RUNS=()
for i in {0..11}; do
  panel_of "$i"
  RUNS+=("$(mlp_name "$RANKING" "$K")" "$(transformer_name "$RANKING" "$K" 16)"
         "$(transformer_name "$RANKING" "$K" 32)")
done
for run in "${RUNS[@]}"; do                 # stop before the long part if a training is missing
  [[ -f "$RUNS_DIR/$run/best.pt" ]] || { echo "missing: $RUNS_DIR/$run/best.pt" >&2; MISSING=1; }
done
[[ -z "${MISSING:-}" ]] || exit 1
python -u 05_imputation/evaluate.py --runs "${RUNS[@]}" --runs-dir "$RUNS_DIR" --out-dir "$OUT_DIR"
