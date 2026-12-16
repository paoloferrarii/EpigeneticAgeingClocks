#!/bin/bash
#SBATCH --job-name=imp-eval
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

# Evaluate train.py runs (mlp or transformer) on test: beta RMSE, z-MSE and clock ages.
# Usage: sbatch scripts/izar_imputation_eval.sh --runs <run> ... --out-dir <dir>
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MLproject1
export HF_HUB_CACHE=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data/clocks
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
python -u 05_imputation/evaluate.py "$@"
