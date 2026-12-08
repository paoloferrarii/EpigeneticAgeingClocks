"""Load what build_dataset.py wrote, and the helpers shared by training, baselines and evaluation."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import AGE_SCALE, INPUT_SETS, SD_THRESHOLD, WORK_DIR  # noqa: E402

SD_FLOOR = 0.02   # z-scores use max(sd, SD_FLOOR): near-constant CpGs do not explode


@dataclass
class Data:
    cpg: pd.DataFrame        # universe table (annotation + train stats), row i = CpG i
    samples: pd.DataFrame    # one row per sample, row j = X[j]
    X: np.ndarray            # samples x universe betas, float16, NaN = not measured

    @property
    def mean(self) -> np.ndarray:
        return np.nan_to_num(self.cpg["mean"].to_numpy(np.float32), nan=0.5)

    @property
    def sdz(self) -> np.ndarray:
        return np.maximum(np.nan_to_num(self.cpg["sd"].to_numpy(np.float32), nan=0.0), SD_FLOOR)

    def rows(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.samples["split"].to_numpy() == split)

    def meta(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        s = self.samples.iloc[rows]
        return {
            "age": (s["age"].to_numpy(np.float32) / AGE_SCALE),   # NaN = unknown
            "sex": s["sex"].to_numpy(np.int64),                   # 0 = unknown
            "smoking": s["smoking"].to_numpy(np.int64),           # 0 = unknown
        }


def load_data(work_dir: Path = WORK_DIR, splits: list[str] | None = None) -> Data:
    """Load the tables and the betas (only the rows of `splits`, all rows if None)."""
    cpg = pd.read_csv(work_dir / "cpg.tsv.gz", sep="\t")
    samples = pd.read_csv(work_dir / "samples.tsv", sep="\t")
    if splits is not None:
        samples = samples[samples["split"].isin(splits)]
    parts = []
    for gse, sub in samples.groupby("gse", sort=False):
        x = np.load(work_dir / "X" / f"{gse}.npy", mmap_mode="r")
        parts.append(np.asarray(x[sub["row"].to_numpy()]))
    samples = pd.concat([sub for _, sub in samples.groupby("gse", sort=False)],
                        ignore_index=True)
    X = np.concatenate(parts) if parts else np.empty((0, len(cpg)), np.float16)
    return Data(cpg=cpg, samples=samples, X=X)


def input_set(cpg: pd.DataFrame, name: str) -> np.ndarray:
    """Boolean mask over the universe: the CpGs whose values the model receives."""
    if name not in INPUT_SETS:
        raise ValueError(f"unknown input set {name!r}: {list(INPUT_SETS)}")
    spec = INPUT_SETS[name]
    observed = cpg["n_obs"].to_numpy() > 0
    if spec is None:
        return observed
    sd = np.nan_to_num(cpg["sd"].to_numpy(), nan=0.0)
    keep = observed & ~cpg["mask_general"].to_numpy(bool) & (sd >= SD_THRESHOLD)
    if spec == "prefilter":
        return keep
    k = int(spec)
    if keep.sum() <= k:
        return keep
    cut = np.sort(sd[keep])[-k]
    top = keep & (sd >= cut)
    return top


def to_z(x: np.ndarray, mean: np.ndarray, sdz: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) - mean) / sdz


def from_z(z: np.ndarray, mean: np.ndarray, sdz: np.ndarray) -> np.ndarray:
    return np.clip(z * sdz + mean, 0.0, 1.0)
