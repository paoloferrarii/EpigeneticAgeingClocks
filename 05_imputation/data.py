"""Load the data for training / baselines / evaluation, and the shared helpers.

load_ewas_data: EWAS Data Hub blood samples (build_ewas.py + make_split.py), the main data.
load_data:      the old standardized GSEs (build_dataset.py), for a later external test.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (AGE_SCALE, ANNOT_TABLE, EWAS_BLOOD, INPUT_SETS, SD_THRESHOLD,  # noqa: E402
                    SEX, SMOKING, WORK_DIR)

SD_FLOOR = 0.02   # z-scores use max(sd, SD_FLOOR): near-constant CpGs do not explode
CAT_FIELDS = ["sex", "smoking", "disease", "tissue"]   # categorical metadata, code 0 = unknown
STATS_BLOCK = 512                                      # sample rows per block for the train stats


@dataclass
class Data:
    cpg: pd.DataFrame        # universe table (annotation + train stats), row i = CpG i
    samples: pd.DataFrame    # one row per sample, row j = X[j]; categorical fields as codes
    X: np.ndarray            # samples x universe betas, float16, NaN = not measured
    # number of codes of each categorical field (including 0 = unknown), for the model
    n_cat: dict[str, int] = field(default_factory=lambda: {"sex": len(SEX) + 1,
                                                           "smoking": len(SMOKING) + 1})

    @property
    def mean(self) -> np.ndarray:
        return np.nan_to_num(self.cpg["mean"].to_numpy(np.float32), nan=0.5)

    @property
    def sdz(self) -> np.ndarray:
        return np.maximum(np.nan_to_num(self.cpg["sd"].to_numpy(np.float32), nan=0.0), SD_FLOOR)

    def rows(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.samples["split"].to_numpy() == split)

    def meta(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """age (scaled, NaN = unknown) and the categorical codes (0 = unknown) of the given rows."""
        s = self.samples.iloc[rows]
        out = {"age": s["age"].to_numpy(np.float32) / AGE_SCALE}
        for k in self.n_cat:
            out[k] = s[k].to_numpy(np.int64)
        return out


def train_stats(beta: np.ndarray, train_rows: np.ndarray) -> pd.DataFrame:
    """Per-CpG mean, sd and number of measured values over the train rows (NaN ignored)."""
    n_cpg = beta.shape[1]
    s, ss, n = np.zeros(n_cpg), np.zeros(n_cpg), np.zeros(n_cpg)
    for a in range(0, len(train_rows), STATS_BLOCK):
        x = np.asarray(beta[np.sort(train_rows[a:a + STATS_BLOCK])], dtype=np.float32)
        ok = ~np.isnan(x)
        x = np.where(ok, x, 0.0)
        s += x.sum(0)
        ss += (x.astype(np.float64) ** 2).sum(0)
        n += ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        sd = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    return pd.DataFrame({"mean": mean, "sd": sd, "n_obs": n.astype(np.int64)})


def load_ewas_data(path: Path = EWAS_BLOOD, splits: list[str] | None = None) -> Data:
    """EWAS blood samples of `splits` (all if None) loaded in RAM, metadata as codes.

    The universe table is the annotation plus mean / sd / n_obs over the train split; these are
    computed once and cached in path/train_stats.npz (recomputed if split.tsv changes)."""
    from build_ewas import load_ewas
    t0 = time.time()
    ewas, _ = load_ewas(path)
    cpg = pd.read_csv(ANNOT_TABLE, sep="\t")
    if cpg["probe"].tolist() != ewas.cpgs:
        raise ValueError("the CpG columns of beta.npy are not in the order of the annotation table")

    split = pd.read_csv(path / "split.tsv", sep="\t", low_memory=False)
    info = json.loads((path / "split_info.json").read_text())

    cache = path / "train_stats.npz"
    stamp = (path / "split.tsv").stat().st_mtime
    if cache.exists() and float(np.load(cache)["stamp"]) == stamp:
        st = np.load(cache)
        stats = pd.DataFrame({"mean": st["mean"], "sd": st["sd"], "n_obs": st["n_obs"]})
    else:
        print("computing the train statistics per CpG ...", flush=True)
        stats = train_stats(ewas.beta, split.loc[split["split"] == "train", "row"].to_numpy())
        np.savez(cache, stamp=stamp, **{k: stats[k].to_numpy() for k in stats})
    cpg = pd.concat([cpg, stats], axis=1)

    if splits is not None:
        split = split[split["split"].isin(splits)].reset_index(drop=True)
    samples = split.rename(columns={"sample_id": "id", "project_id": "gse"})
    for k in CAT_FIELDS:                      # strings -> codes, position in split_info + 1
        codes = {name: i + 1 for i, name in enumerate(info[k])}
        samples[k + "_name"] = samples[k]
        samples[k] = samples[k].map(codes).fillna(0).astype(np.int64)
    rows = samples["row"].to_numpy()
    order = np.argsort(rows)                  # read the memmap in increasing row order
    X = np.empty((len(rows), ewas.beta.shape[1]), dtype=np.float16)
    for a in range(0, len(rows), STATS_BLOCK):
        idx = order[a:a + STATS_BLOCK]
        X[idx] = ewas.beta[rows[idx]]
    n_cat = {k: len(info[k]) + 1 for k in CAT_FIELDS}
    print(f"loaded {len(samples)} samples x {X.shape[1]} CpGs ({X.nbytes / 2**30:.1f} GB) "
          f"in {time.time() - t0:.0f}s", flush=True)
    return Data(cpg=cpg, samples=samples, X=X, n_cat=n_cat)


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
    """Boolean mask over the universe: the CpGs whose values the model receives.

    Supports config.INPUT_SETS keys as well as 'tsv:<ranking.tsv>:<top_k>' for ranked lists.
    """
    if name.startswith("tsv:"):
        _, rest = name.split(":", 1)
        path_str, k_str = rest.rsplit(":", 1)
        k = int(k_str)
        rk = pd.read_csv(path_str, sep="\t", usecols=["cpg_id", "rank"]).sort_values("rank")
        top_ids = set(rk["cpg_id"].iloc[:k])
        mask = cpg["probe"].isin(top_ids).to_numpy(bool)
        if int(mask.sum()) == 0:
            raise ValueError(f"no probes from {path_str} matched universe")
        return mask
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
