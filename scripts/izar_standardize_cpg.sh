#!/bin/bash
#SBATCH --job-name=std-cpg
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

# Uso: sbatch scripts/izar_standardize_cpg.sh            -> tutti i GSE
#      sbatch scripts/izar_standardize_cpg.sh GSE197674  -> solo i GSE indicati
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MLproject1
python -u 01_data_download/standardize_cpg.py "$@"