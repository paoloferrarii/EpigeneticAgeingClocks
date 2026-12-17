"""EWAS blood data for the imputation, the same for every method.

    MethylationData      the samples of the requested splits in RAM, with the statistics of the
                         train split. The regressions read it directly, by blocks of CpGs.
    MethylationDataset   PyTorch dataset over one split of MethylationData, for a given panel:
                         it goes into a torch DataLoader and serves the MLP and the transformer.
    load_panel           the measured panel: the first K CpGs of a ranking

They only serve the data (z-scores and metadata codes, NaN = not measured / unknown): filling the
missing values, encoding the metadata, masking etc. are up to each model.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ewas import load_ewas  # noqa: E402
from config import AGE_SCALE, ANNOT_TABLE, EWAS_BLOOD  # noqa: E402

SD_FLOOR = 0.02   # z-scores use max(sd, SD_FLOOR): near-constant CpGs do not explode
CAT_FIELDS = ["sex", "smoking", "disease", "tissue"]   # categorical metadata, code 0 = unknown
STATS_BLOCK = 512                                      # sample rows read at a time


# --------------------------------------------------------------------------
# Z-SCORES
# --------------------------------------------------------------------------
def to_z(x: np.ndarray, mean: np.ndarray, sdz: np.ndarray) -> np.ndarray:
    """Betas -> z-scores (float32)."""
    return (x.astype(np.float32) - mean) / sdz


def from_z(z: np.ndarray, mean: np.ndarray, sdz: np.ndarray) -> np.ndarray:
    """z-scores -> betas, clipped to [0, 1]."""
    return np.clip(z * sdz + mean, 0.0, 1.0)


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


# --------------------------------------------------------------------------
# DATA IN RAM
# --------------------------------------------------------------------------
@dataclass
class MethylationData:
    cpg: pd.DataFrame        # universe table (annotation + train stats), row i = CpG i
    samples: pd.DataFrame    # one row per sample, row j = X[j]; categorical fields as codes
    X: np.ndarray            # samples x universe betas, float16, NaN = not measured
    n_cat: dict[str, int]    # number of codes of each categorical field, including 0 = unknown

    @classmethod
    def load(cls, path: Path = EWAS_BLOOD, splits: list[str] | None = None) -> MethylationData:
        """EWAS blood samples of `splits` (all if None) loaded in RAM, metadata as codes.

        The universe table is the annotation plus mean / sd / n_obs over the train split; these
        are computed once and cached in path/train_stats.npz (recomputed if split.tsv changes)."""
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
        return cls(cpg=cpg, samples=samples, X=X, n_cat=n_cat)

    @property
    def mean(self) -> np.ndarray:
        """Train mean of each CpG."""
        return np.nan_to_num(self.cpg["mean"].to_numpy(np.float32), nan=0.5)

    @property
    def sdz(self) -> np.ndarray:
        """Train sd of each CpG, at least SD_FLOOR."""
        return np.maximum(np.nan_to_num(self.cpg["sd"].to_numpy(np.float32), nan=0.0), SD_FLOOR)

    def rows(self, split: str) -> np.ndarray:
        """Row indices (in samples and X) of a split."""
        return np.flatnonzero(self.samples["split"].to_numpy() == split)

    def meta(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """age (scaled, NaN = unknown) and the categorical codes (0 = unknown) of the given rows."""
        s = self.samples.iloc[rows]
        out = {"age": s["age"].to_numpy(np.float32) / AGE_SCALE}
        for k in self.n_cat:
            out[k] = s[k].to_numpy(np.int64)
        return out

    def z_block(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """z-scores of the given rows x columns of X (float32, NaN = not measured)."""
        return to_z(self.X[np.ix_(rows, cols)], self.mean[cols], self.sdz[cols])


# --------------------------------------------------------------------------
# PANEL
# --------------------------------------------------------------------------
def load_panel(cpg: pd.DataFrame, ranking: str | Path, k: int) -> np.ndarray:
    """Boolean mask over the universe: the first k CpGs of a ranking (TSV with cpg_id, rank)."""
    rk = pd.read_csv(ranking, sep="\t", usecols=["cpg_id", "rank"]).sort_values("rank")
    mask = cpg["probe"].isin(set(rk["cpg_id"].iloc[:k])).to_numpy(bool)
    if not mask.any():
        raise ValueError(f"no CpG of {ranking} is in the universe")
    return mask


def parse_panel(spec: str) -> tuple[str, int]:
    """'tsv:<ranking.tsv>:<k>' (the panel as stored in the checkpoints) -> (ranking, k)."""
    if not spec.startswith("tsv:"):
        raise ValueError(f"panel {spec!r}: expected tsv:<ranking.tsv>:<k>")
    ranking, k = spec[len("tsv:"):].rsplit(":", 1)
    return ranking, int(k)


# --------------------------------------------------------------------------
# PYTORCH DATASET
# --------------------------------------------------------------------------
class MethylationDataset(Dataset):
    """The samples of one split: the panel and the metadata as input, every other CpG as target.

    Item (a dict; the default collate of DataLoader stacks the samples into a batch):
        z_panel   z-scores of the panel CpGs (panel_idx), NaN = not measured
        meta      age (scaled, NaN = unknown) and the categorical codes (0 = unknown)
        target    z-scores of the CpGs to reconstruct (target_idx), NaN = not measured
    """

    def __init__(self, data: MethylationData, split: str, panel: np.ndarray):
        """panel: boolean mask over the universe (load_panel)."""
        observed = data.cpg["n_obs"].to_numpy() > 0          # measured in at least one train sample
        self.panel_idx = np.flatnonzero(panel & observed)
        self.target_idx = np.flatnonzero(~panel & observed)
        self.X = data.X
        self.rows = data.rows(split)
        self.meta = data.meta(self.rows)
        self.mean, self.sdz = data.mean, data.sdz
        self.n_cat = data.n_cat                                       # needed to build a model
        self.chrom = data.cpg["chrom_idx"].to_numpy(np.int64)         # chromosome of each CpG

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        z = to_z(self.X[self.rows[i]], self.mean, self.sdz)
        return {"z_panel": z[self.panel_idx],
                "meta": {k: v[i] for k, v in self.meta.items()},
                "target": z[self.target_idx]}
