#!/bin/bash
# Meta and Ridge on one panel, to submit in a loop (02 does the 12 panels in one job). On Izar.
# Usage: sbatch scripts/imputation/regression_one.sbatch <ranking> <25|50|100>
#SBATCH --job-name=imp-regression
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source scripts/imputation/common.sh
python -u 04_imputation/ridge_meta_regressions.py --ranking "$RANKINGS_DIR/$1.tsv" \
  --k "${2}000" --out-dir "$OUT_DIR"
