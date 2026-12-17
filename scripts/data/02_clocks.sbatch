#!/bin/bash
# Data 2: the pyaging clocks and the CpGs each one uses -> data/clocks/
# Usage (Izar): sbatch scripts/data/02_clocks.sbatch          (arguments: only the clocks named)
#SBATCH --job-name=data-clocks
#SBATCH --account=cs-433
#SBATCH --partition=gpu
#SBATCH --qos=build
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"
umask 002                                   # files writable by the group
export HF_HUB_CACHE="${EPICLOCK_DATA:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data}/clocks"
unset HF_HUB_OFFLINE
python -u 03_clocks/download_clocks.py "$@"
