"""What the four rankings share: train data, candidate CpGs, SVD and the output file.

Every method has a function rank_<method>(data, depth, seed) -> (order, score):
    order   positions in the universe of all the candidate CpGs, best first
    score   score of each of them, in the same order
The first `depth` CpGs follow the rule of the method; the others are never used in a panel and
are only there to complete the list.
"""
from __future__ import annotations

import sys
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EWAS_BLOOD, NA_THRESHOLD, SD_THRESHOLD  # noqa: E402
from dataset import MethylationData  # noqa: E402

EPS = 1e-6
SVD_RANK = 1_000
SVD_BLOCK = 16_384      # CpGs per block


class TrainData:
    """The train split only, and which CpGs can be selected."""

    def __init__(self, path: Path = EWAS_BLOOD):
        data = MethylationData.load(path, splits=["train"])
        self.X = data.X                                   # samples x universe, NaN = not measured
        self.cpg = data.cpg
        self.mean = data.mean
        self.sd = np.nan_to_num(self.cpg["sd"].to_numpy(np.float32), nan=0.0)
        self.observed = self.cpg["n_obs"].to_numpy() > 0
        self.na_frac = 1.0 - self.cpg["n_obs"].to_numpy(np.float64) / len(self.X)
        # unreliable probes, near-constant CpGs and CpGs with many missing values are excluded
        self.is_candidate = (self.observed & ~self.cpg["mask_general"].to_numpy(bool)
                             & (self.sd >= SD_THRESHOLD) & (self.na_frac <= NA_THRESHOLD))
        self.candidates = np.flatnonzero(self.is_candidate)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tensor(self, cols: np.ndarray, rows: np.ndarray | None = None) -> torch.Tensor:
        """Betas of the given CpGs (samples x CpGs, float32) on the device."""
        x = self.X[:, cols] if rows is None else self.X[np.ix_(rows, cols)]
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def unit_columns(self, cols: np.ndarray) -> torch.Tensor:
        """Betas centred on the train mean, missing = 0, each CpG scaled to norm 1: the product
        of two columns is their correlation."""
        x = self.tensor(cols)
        c = torch.where(torch.isnan(x), 0.0, x - torch.as_tensor(self.mean[cols], device=self.device))
        norm = torch.linalg.norm(c, dim=0)
        return torch.where(norm > EPS, c / norm.clamp(min=EPS), 0.0)

    @cached_property
    @torch.no_grad()
    def svd(self) -> tuple[np.ndarray, np.ndarray]:
        """(S, V): the first SVD_RANK singular values and right singular vectors of the candidate
        columns, through the samples x samples Gram matrix. Row i of V = candidate i.
        Computed once, shared by clustering and svd_qr."""
        n, cand = len(self.X), self.candidates
        blocks = [cand[a:a + SVD_BLOCK] for a in range(0, len(cand), SVD_BLOCK)]
        g = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for cols in blocks:
            z = self.unit_columns(cols)
            g.addmm_(z, z.T)
        evals, evecs = torch.linalg.eigh(0.5 * (g.double() + g.double().T))
        r = min(SVD_RANK, n, len(cand))
        s = torch.sqrt(evals.flip(0)[:r].clamp(min=1e-12)).float()
        u = evecs.flip(1)[:, :r].float()
        v = np.concatenate([((self.unit_columns(c).T @ u) * (1.0 / s)).cpu().numpy() for c in blocks])
        return s.cpu().numpy(), v


def write_ranking(path: Path, data: TrainData, order: np.ndarray, score: np.ndarray) -> None:
    """TSV with every CpG of the universe (cpg_id, score, rank). The excluded CpGs go to the
    bottom, without a score: fewest missing values first, then highest sd."""
    if not np.array_equal(np.sort(order), data.candidates):
        raise ValueError(f"{path.name}: the order is not a permutation of the candidate CpGs")
    tail = np.flatnonzero(~data.is_candidate)
    sd = np.where(data.observed, data.sd, -1.0)
    tail = tail[np.lexsort((tail, -sd[tail], data.na_frac[tail]))]
    df = pd.DataFrame({"cpg_id": data.cpg["probe"].to_numpy()[np.concatenate([order, tail])],
                       "score": np.concatenate([score, np.full(len(tail), np.nan)]),
                       "rank": np.arange(1, len(data.cpg) + 1)})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, float_format="%.8g")
    print(f"wrote {path}", flush=True)
