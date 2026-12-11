#!/bin/bash
#SBATCH --job-name=imp-prep
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out

# Annotations (needs internet) + dataset build for the CpG imputer.
# Uso: sbatch scripts/izar_imputation_prep.sh
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MLproject1
python -u 05_imputation/download_annotation.py
python -u 05_imputation/build_dataset.py
