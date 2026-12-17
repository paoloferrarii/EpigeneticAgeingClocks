#!/bin/bash
# Data 1: the GEO cohorts -> data/01_raw/, then CpG matrices and metadata -> data/02_standardized/
# Finished downloads are skipped, so the job can be submitted again if it stops.
# Usage (Izar): sbatch scripts/data/01_geo.sbatch
# On Jed and Kuma the partition and the QoS change: see docs/scitas/.
#SBATCH --job-name=data-geo
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"
umask 002                                   # files writable by the group
python -u 01_data_download/geo_data_download_raw.py
python -u 01_data_download/standardize_cpg.py
python -u 01_data_download/standardize_meta.py
