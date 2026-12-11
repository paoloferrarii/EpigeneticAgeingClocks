#!/bin/bash
# Adaptive SLURM launcher for Kuma and Izar (auto-detects cluster from hostname).
#
# Usage:
#   bash scripts/submit_feature_selection.sh                              # auto-detect Kuma/Izar
#   bash scripts/submit_feature_selection.sh --gpu h100 -- --skip-existing
#   bash scripts/submit_feature_selection.sh --cluster izar -- --methods baselines,eval
#   bash scripts/submit_feature_selection.sh --dry-run
set -euo pipefail

CLUSTER="${CLUSTER:-auto}"
ACCOUNT="${SLURM_ACCOUNT:-cs-433}"
GPU_TYPE=""
CPUS="${CPUS:-8}"
MEM="${MEM:-128G}"
TIME="${TIME:-06:00:00}"
JOB_SCRIPT="${JOB_SCRIPT:-scripts/feature_selection.sbatch}"
JOB_NAME="${JOB_NAME:-cpg-featsel}"
DRY_RUN=0
PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cluster) CLUSTER="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --gpu)     GPU_TYPE="$2"; shift 2 ;;
    --cpus)    CPUS="$2"; shift 2 ;;
    --mem)     MEM="$2"; shift 2 ;;
    --time)    TIME="$2"; shift 2 ;;
    --script)  JOB_SCRIPT="$2"; shift 2 ;;
    --name)    JOB_NAME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --)        shift; PASS_ARGS+=("$@"); break ;;
    *)         PASS_ARGS+=("$1"); shift ;;
  esac
done

if [[ "$CLUSTER" == "auto" ]]; then
  HOST="$(hostname -s 2>/dev/null || hostname)"
  case "$HOST" in
    kuma*) CLUSTER="kuma" ;;
    izar*) CLUSTER="izar" ;;
    *) echo "ERROR: cannot infer cluster from host '$HOST'; pass --cluster kuma|izar" >&2; exit 1 ;;
  esac
fi

case "$CLUSTER" in
  kuma)
    PARTITION="${GPU_TYPE:-l40s}"   # l40s (48G) or h100 (80G)
    QOS="${QOS:-academic}"          # cs-433 uses academic QoS on Kuma
    ;;
  izar)
    PARTITION="${GPU_TYPE:-gpu}"
    QOS="${QOS:-normal}"
    ;;
  *)
    echo "ERROR: unsupported cluster '$CLUSTER' (expected kuma or izar)" >&2; exit 1 ;;
esac

mkdir -p logs
CMD=(
  sbatch
  --job-name="$JOB_NAME"
  --account="$ACCOUNT"
  --partition="$PARTITION"
  --qos="$QOS"
  --gres=gpu:1
  --cpus-per-task="$CPUS"
  --mem="$MEM"
  --time="$TIME"
  "$JOB_SCRIPT"
  "${PASS_ARGS[@]}"
)

echo "[submit] cluster=$CLUSTER account=$ACCOUNT partition=$PARTITION qos=$QOS mem=$MEM time=$TIME"
echo "[submit] ${CMD[*]}"
if [[ "$DRY_RUN" -eq 0 ]]; then
  "${CMD[@]}"
fi
