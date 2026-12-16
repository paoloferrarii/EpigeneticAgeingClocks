# Shared by the jobs of this folder (sourced, not submitted): environment, panels and run names.
# The names are those that docs/report/fig_scripts/data.py looks for.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-MLproject1}"
umask 002                                   # the group can resume and evaluate the runs

export EPICLOCK_DATA="${EPICLOCK_DATA:-/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data}"
export HF_HUB_CACHE="$EPICLOCK_DATA/clocks"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

RANKINGS_DIR="$EPICLOCK_DATA/05_imputation/rankings"
RUNS_DIR="$EPICLOCK_DATA/05_imputation/models"
OUT_DIR="${OUT_DIR:-results/imputation}"

# the 12 panels of the report: 4 rankings x 3 sizes (in thousands of CpGs)
RANKINGS=(cluster_hybrid_complete svd_qr mi_mrmr_diff_lam2.0 variance_na20)
KS=(25 50 100)

# panel_of <0-11>: sets RANKING and K
panel_of() {
  RANKING="${RANKINGS[$(($1 / ${#KS[@]}))]}"
  K="${KS[$(($1 % ${#KS[@]}))]}"
}

mlp_name() { echo "mlp_$1_$2k"; }           # <ranking> <k>

transformer_name() {                        # <ranking> <k> <d>
  if [[ "$2" == 50 ]]; then echo "$1_d$3"; else echo "$1_k$2_d$3"; fi
}

echo "[job] host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none}"
