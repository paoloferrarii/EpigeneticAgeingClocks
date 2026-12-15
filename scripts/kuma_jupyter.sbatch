#!/bin/bash
# Jupyter Lab on Kuma L40S (GPU). Submit from kuma login:
#   mkdir -p logs
#   sbatch scripts/kuma_jupyter.sbatch
#   squeue -u "$USER"
# Then open the log for the URL/token and tunnel (see footer).
#
#SBATCH --job-name=jupyter
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry}"
cd "$PROJECT_DIR"
mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"

export HF_HUB_CACHE="${HF_HUB_CACHE:-$PROJECT_DIR/data/clocks}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# pick a free high port (avoid 8888 conflicts with Cursor)
PORT="${JUPYTER_PORT:-$((18800 + RANDOM % 200))}"
HOST="$(hostname -s)"

echo "[jupyter] host=${HOST} port=${PORT} job=${SLURM_JOB_ID} mem=46G cpus=8"
echo "[jupyter] project=${PROJECT_DIR}"
free -h | head -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

echo
echo "===== TUNNEL (run on your laptop or from kuma2) ====="
echo "ssh -N -L 127.0.0.1:1889:127.0.0.1:${PORT} ${HOST}"
echo "Then open: http://127.0.0.1:1889/lab?token=...  (token below / in this log)"
echo "===================================================="
echo

# --NotebookApp / ServerApp both for older/newer jupyter
jupyter lab --no-browser --ip=127.0.0.1 --port="${PORT}" \
  --ServerApp.root_dir="${PROJECT_DIR}" \
  --ServerApp.allow_origin='*' \
  --ServerApp.port_retries=50
