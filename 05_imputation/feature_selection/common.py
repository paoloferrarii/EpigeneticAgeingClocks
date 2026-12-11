"""Leak-free EWAS train/val loading, candidate filtering, ranking I/O, seeding, and timings."""
from __future__ import annotations

import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

IMPUTATION_DIR = Path(__file__).resolve().parent.parent
if str(IMPUTATION_DIR) not in sys.path:
    sys.path.insert(0, str(IMPUTATION_DIR))

from build_ewas import load_ewas  # noqa: E402
from config import ANNOT_TABLE, EWAS_BLOOD, SD_THRESHOLD  # noqa: E402
from data import STATS_BLOCK, train_stats  # noqa: E402

DEFAULT_MAX_NA = 0.20
MIN_SD_EPS = 1e-6


def seed_everything(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")


def reset_gpu_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


@dataclass
class TrainBundle:
    cpg: pd.DataFrame       # universe annotation + train-only mean, sd, n_obs, na_frac_train
    X_train: np.ndarray     # (N_train, P) float16, NaN = missing
    train_rows: np.ndarray  # row indices into beta.npy for split == "train"
    data_dir: Path

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_cpg(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def mean(self) -> np.ndarray:
        return np.nan_to_num(self.cpg["mean"].to_numpy(np.float32), nan=0.5)

    @property
    def sd(self) -> np.ndarray:
        return np.nan_to_num(self.cpg["sd"].to_numpy(np.float32), nan=0.0)

    @property
    def na_frac(self) -> np.ndarray:
        return self.cpg["na_frac_train"].to_numpy(np.float32)

    @property
    def observed_mask(self) -> np.ndarray:
        return self.cpg["n_obs"].to_numpy(np.int64) > 0

    def candidate_mask(self, max_na: float | None = DEFAULT_MAX_NA, sd_min: float = SD_THRESHOLD) -> np.ndarray:
        m = self.observed_mask & ~self.cpg["mask_general"].to_numpy(bool) & (self.sd >= sd_min)
        return m & (self.na_frac <= max_na) if max_na is not None else m

    def standardized_chunk(self, cols: np.ndarray, dev: torch.device, unit_norm: bool = False) -> torch.Tensor:
        """Center columns by train mean, zero NaNs; L2-normalize if unit_norm else divide by train sd."""
        x = torch.as_tensor(self.X_train[:, cols], dtype=torch.float32, device=dev)
        mu = torch.as_tensor(self.mean[cols], dtype=torch.float32, device=dev)
        c = torch.where(torch.isnan(x), torch.zeros_like(x), x - mu)
        scale = torch.linalg.norm(c, dim=0) if unit_norm else torch.as_tensor(self.sd[cols], dtype=torch.float32, device=dev)
        return torch.where((scale > MIN_SD_EPS)[None, :], c / scale.clamp(min=MIN_SD_EPS), 0.0)


def _read_beta_rows(beta: np.ndarray, rows: np.ndarray) -> np.ndarray:
    order = np.argsort(rows)
    out = np.empty((len(rows), beta.shape[1]), dtype=np.float16)
    for a in range(0, len(rows), STATS_BLOCK):
        idx = order[a:a + STATS_BLOCK]
        out[idx] = beta[rows[idx]]
    return out


def load_ewas_train(data_dir: Path = EWAS_BLOOD, annot_path: Path = ANNOT_TABLE) -> TrainBundle:
    """Load strictly train split via split['row']; ignore beta.npy[-1] global na_cpg."""
    t0 = time.perf_counter()
    ewas, _ = load_ewas(data_dir)
    cpg = pd.read_csv(annot_path, sep="\t")
    if cpg["probe"].tolist() != ewas.cpgs:
        raise ValueError("beta.npy columns do not match cpg_annotation.tsv.gz")

    split_path = data_dir / "split.tsv"
    split = pd.read_csv(split_path, sep="\t", low_memory=False)
    train_rows = split.loc[split["split"] == "train", "row"].to_numpy(np.int64)
    n_train = len(train_rows)

    cache, stamp = data_dir / "train_stats.npz", split_path.stat().st_mtime
    if cache.exists() and float(np.load(cache)["stamp"]) == stamp:
        st = np.load(cache)
        stats = pd.DataFrame({k: st[k] for k in ("mean", "sd", "n_obs")})
    else:
        stats = train_stats(ewas.beta, train_rows)
        try:
            np.savez(cache, stamp=stamp, **{k: stats[k].to_numpy() for k in stats})
        except OSError:
            pass
    if int(stats["n_obs"].max()) > n_train:
        raise ValueError("train_stats n_obs exceeds N_train")
    stats["na_frac_train"] = 1.0 - stats["n_obs"].to_numpy(np.float64) / float(n_train)
    cpg = pd.concat([cpg.reset_index(drop=True), stats.reset_index(drop=True)], axis=1)

    X_train = _read_beta_rows(ewas.beta, train_rows)
    print(f"[common] train {n_train:,}x{X_train.shape[1]:,} ({X_train.nbytes / 2**30:.1f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return TrainBundle(cpg=cpg, X_train=X_train, train_rows=train_rows, data_dir=data_dir)


def load_ewas_split_matrix(split_name: str, data_dir: Path = EWAS_BLOOD) -> tuple[np.ndarray, pd.DataFrame]:
    ewas, _ = load_ewas(data_dir)
    split = pd.read_csv(data_dir / "split.tsv", sep="\t", low_memory=False)
    sub = split.loc[split["split"] == split_name].reset_index(drop=True)
    return _read_beta_rows(ewas.beta, sub["row"].to_numpy(np.int64)), sub


def build_full_ranking(
    cpg: pd.DataFrame,
    cand_mask: np.ndarray,
    scores: np.ndarray | None = None,
    cand_order: np.ndarray | None = None,
    ordered_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rank all 485,505 CpGs (cpg_id, score, rank); filtered-out probes go at bottom sorted by (na_frac_train, -sd)."""
    n_cpg = len(cpg)
    cand_mask = np.asarray(cand_mask, dtype=bool)
    cand_idx = np.flatnonzero(cand_mask)
    na = np.nan_to_num(cpg["na_frac_train"].to_numpy(np.float64), nan=1.0)
    sd = np.nan_to_num(cpg["sd"].to_numpy(np.float64), nan=-1.0)

    tail = np.flatnonzero(~cand_mask)
    tail = tail[np.lexsort((tail, -sd[tail], na[tail]))]

    if cand_order is not None:
        ranked = np.asarray(cand_order, dtype=np.int64)
        assert len(ranked) == len(cand_idx) and np.array_equal(np.sort(ranked), cand_idx)
        sc = np.asarray(ordered_scores, dtype=np.float64) if ordered_scores is not None else np.arange(len(ranked), 0, -1, dtype=np.float64)
    else:
        assert scores is not None
        arr = np.asarray(scores, dtype=np.float64)
        sc_raw = arr[cand_idx] if len(arr) == n_cpg else arr
        bad = ~np.isfinite(sc_raw)
        perm = np.lexsort((cand_idx, -sd[cand_idx], na[cand_idx], -np.where(bad, -np.inf, sc_raw), bad))
        ranked, sc = cand_idx[perm], sc_raw[perm]

    full_idx = np.concatenate([ranked, tail])
    full_sc = np.concatenate([sc, np.full(len(tail), np.nan, dtype=np.float64)])
    return pd.DataFrame({"cpg_id": cpg["probe"].to_numpy()[full_idx], "score": full_sc, "rank": np.arange(1, n_cpg + 1, dtype=np.int64)})


def write_ranking(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    df.to_csv(tmp, sep="\t", index=False, float_format="%.8g")
    tmp.replace(path)
    print(f"[write] {path} ({len(df):,} rows)", flush=True)


def stratified_anchor_indices(cpg: pd.DataFrame, n_anchors: int, seed: int = 0) -> np.ndarray:
    """Stratified sample of observed CpGs across (chrom_idx, dens_2k bin, variance decile)."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(cpg["n_obs"].to_numpy(np.int64) > 0)
    if n_anchors >= len(pool):
        return np.sort(pool)
    sd = np.nan_to_num(cpg["sd"].to_numpy(np.float64)[pool], nan=0.0)
    vdec = pd.qcut(pd.Series(sd).rank(method="first"), q=10, labels=False).to_numpy()
    ch = cpg["chrom_idx"].to_numpy(np.int64)[pool]
    dbin = np.digitize(np.nan_to_num(cpg["dens_2k"].to_numpy(np.float64)[pool], nan=0.0), [1, 5, 15]) if "dens_2k" in cpg.columns else np.zeros_like(ch)
    strata = ch * 100 + dbin * 10 + vdec
    uniq, counts = np.unique(strata, return_counts=True)
    exact = counts * (n_anchors / float(len(pool)))
    alloc = np.minimum(np.floor(exact).astype(np.int64), counts)
    rem = n_anchors - int(alloc.sum())
    if rem > 0:
        alloc[np.argsort(-np.where(alloc < counts, exact - alloc, -1.0))[:rem]] += 1
    chosen = [rng.choice(pool[strata == s], size=int(k), replace=False) for s, k in zip(uniq, alloc) if k > 0]
    return np.sort(np.concatenate(chosen).astype(np.int64))


class TimingLogger:
    COLS = ["method", "preprocessing_s", "scoring_s", "selection_s", "total_s", "peak_cpu_mb", "peak_gpu_mb", "device", "n_candidates", "notes"]

    def __init__(self, path: Path):
        self.path = path

    def record(self, method: str, prep_s: float, score_s: float, sel_s: float, dev: torch.device, n_cand: int, notes: str = "") -> dict:
        row = {
            "method": method, "preprocessing_s": round(prep_s, 3), "scoring_s": round(score_s, 3),
            "selection_s": round(sel_s, 3), "total_s": round(prep_s + score_s + sel_s, 3),
            "peak_cpu_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated(dev) / 1024.0**2, 1) if dev.type == "cuda" else 0.0,
            "device": str(dev), "n_candidates": int(n_cand), "notes": notes,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(self.path, sep="\t") if self.path.exists() else pd.DataFrame(columns=self.COLS)
        df = pd.concat([df[df["method"] != method], pd.DataFrame([row])], ignore_index=True)
        tmp = self.path.with_suffix(f".tmp.{os.getpid()}")
        df.to_csv(tmp, sep="\t", index=False)
        tmp.replace(self.path)
        print(f"[timing] {method}: {row['total_s']:.1f}s (prep={row['preprocessing_s']:.1f}, score={row['scoring_s']:.1f}, sel={row['selection_s']:.1f}) | CPU={row['peak_cpu_mb']:.0f}MB GPU={row['peak_gpu_mb']:.0f}MB", flush=True)
        return row
