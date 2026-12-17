#!/bin/bash
# Data 3: EWAS Data Hub blood samples (about 39 GB to download) -> data/05_imputation/ewas_blood/
# The order matters: the conversion needs the CpG annotation, the split needs the converted data.
# If the download is cut by the time limit, submit again: it continues from the finished chunks.
# It rewrites beta.npy and split.tsv: do not run it while other jobs are reading them.
# Usage (Izar): sbatch scripts/data/03_ewas.sbatch
#SBATCH --job-name=data-ewas
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"
umask 002                                   # files writable by the group
python -u 05_imputation/download_annotation.py
python -u 05_imputation/download_ewas.py
python -u 05_imputation/build_ewas.py
python -u 05_imputation/make_split.py
