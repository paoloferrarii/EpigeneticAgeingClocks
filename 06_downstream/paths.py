"""Code checkout vs shared data - same default as 05_imputation/config.py.

  code:  wherever this repo is (e.g. ~/EpigeneticAgeingClocks)
  data:  EPICLOCK_DATA, default /work/.../ML4Science_Barry/data

Override once per shell if needed:
  export EPICLOCK_DATA=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data
"""
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get(
    "EPICLOCK_DATA",
    "/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data",
))
PROJECT = DATA.parent
RESULTS = PROJECT / "results"
RUNS = DATA / "05_imputation" / "runs"
BASELINES_50K = DATA / "05_imputation" / "baselines" / "50k_12dic"
CLOCK_AGES = RUNS / "_clock_ages_summary"
EVAL = RESULTS / "eval"

# Project defaults for 06_downstream/ops.py (edit here, not in ops).
PANEL_RANKING = "data/feature_rankings_v2/cluster_hybrid_complete.tsv"
PANEL_SIZE = 50_000
DEFAULT_PANEL = f"tsv:{PANEL_RANKING}:{PANEL_SIZE}"
GSE_DISEASE = "GSE42861"
RIDGE_DIAG = EVAL / "ridge_weight_diagnostics_cluster50k"
