#!/bin/bash
# Step 2: Meta and Ridge on the 12 panels, fit and test evaluation, one panel after the other
# -> results/imputation/. Runs on Izar: it needs RAM (about 90 GB), not the GPU.
# Usage: sbatch scripts/imputation/02_regressions.sbatch
#SBATCH --job-name=imp-regressions
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source scripts/imputation/common.sh
for i in {0..11}; do
  panel_of "$i"
  echo "=== $RANKING ${K}k"
  python -u 05_imputation/ridge_meta_regressions.py --ranking "$RANKINGS_DIR/$RANKING.tsv" \
    --k "${K}000" --out-dir "$OUT_DIR"
done
