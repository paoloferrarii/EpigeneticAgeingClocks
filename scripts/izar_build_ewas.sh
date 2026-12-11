#!/bin/bash
#SBATCH --job-name=ewas-build
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out

# Convert the EWAS Data Hub zips into data/05_imputation/ewas_blood (beta.npy, samples.tsv, cpgs.txt).
# Uso: sbatch scripts/izar_build_ewas.sh
# Uses the base conda python (numpy, pandas), as the download jobs did.
set -e
python -u 05_imputation/build_ewas.py "$@"
