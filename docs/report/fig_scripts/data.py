"""Where the figures read their numbers, and what they expect to find.

    results/<name>.csv              one row of metrics (evaluate.py, ridge_meta_regressions.py)
    results/<name>_clock_ages.csv   clock ages per sample, true (_complete) and reconstructed
    runs/<run>/log.tsv              one row per epoch (train.py)
    explore/sample_qc.tsv           one row per sample (explore_ewas.py)

`<name>` is the name of the run for a trained model (train.py --run) and
<method>_<ranking>_<k> for the regressions. RESULT_NAME says which name holds each
(method, panel, K) of the report: change it there if the runs are named differently.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"              # evaluate.py / ridge_meta_regressions.py --out-dir
RUNS_DIR = REPO_ROOT / "results" / "runs"        # train.py --runs-dir
EXPLORE_DIR = REPO_ROOT / "results" / "explore"  # explore_ewas.py, folder of the sample table

KS = [25, 50, 100]                               # panel sizes of the report, in thousands


def result_name(method: str, panel: str, k: int) -> str:
    """Name of the result files of one (method, panel, K), as the scripts write them."""
    if method in ("meta", "ridge"):
        return f"{method}_{panel}_{k * 1000}"         # ridge_meta_regressions.py
    if method == "mlp":
        return f"mlp_{panel}_{k}k"                    # train.py --run
    return f"{panel}_d16" if k == 50 else f"{panel}_k{k}_d16"   # transformer runs of the report


def read_metrics(name: str, results_dir: Path = RESULTS_DIR) -> pd.Series | None:
    """The row of metrics of a run, or None if it has not been evaluated yet."""
    path = results_dir / f"{name}.csv"
    return pd.read_csv(path).iloc[0] if path.exists() else None


def read_clock_ages(name: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame | None:
    """Clock ages per sample of a run, only the samples with a known age, or None."""
    path = results_dir / f"{name}_clock_ages.csv"
    if not path.exists():
        return None
    ages = pd.read_csv(path, index_col=0)
    return ages[ages["age"].notna()]


def read_log(run: str, runs_dir: Path = RUNS_DIR) -> pd.DataFrame | None:
    """Training log of a run (one row per epoch), or None."""
    path = runs_dir / run / "log.tsv"
    return pd.read_csv(path, sep="\t") if path.exists() else None


def read_sample_qc(explore_dir: Path = EXPLORE_DIR) -> pd.DataFrame | None:
    """Per-sample quality control written by explore_ewas.py, or None."""
    path = explore_dir / "sample_qc.tsv"
    return pd.read_csv(path, sep="\t") if path.exists() else None
