#!/bin/bash
#SBATCH --job-name=epiclock-jed
#SBATCH --partition=academic
#SBATCH --qos=serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry}"
cd "$PROJECT_DIR"
mkdir -p logs
export EPICLOCK_DATA_ROOT="${EPICLOCK_DATA_ROOT:-$PROJECT_DIR/data}"
python 01_data_download/geo_data_download_raw.py
python 01_data_download/standardize_cpg.py
python 01_data_download/standardize_meta.py
