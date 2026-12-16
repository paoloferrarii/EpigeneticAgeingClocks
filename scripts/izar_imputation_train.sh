#!/bin/bash
#SBATCH --job-name=imp-train
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# Train an imputer (mlp or transformer). Resubmitting the same --run resumes from last.pt.
# Usage: sbatch scripts/izar_imputation_train.sh --model transformer --run svd_qr_d16 \
#            --ranking <ranking.tsv> --k 50000
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MLproject1
python -u 05_imputation/train.py "$@"
