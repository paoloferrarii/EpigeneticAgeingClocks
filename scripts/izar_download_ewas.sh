#!/bin/bash
#SBATCH --job-name=ewas-dl
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

# Download the EWAS Data Hub blood bundles (~39 GB) into data/ewas_datahub (needs internet).
# Restartable: submit again and it continues from the chunks already downloaded.
# Uso: sbatch scripts/izar_download_ewas.sh            (extra args go to download_ewas.py)
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MLproject1
python -u 05_imputation/download_ewas.py "$@"
