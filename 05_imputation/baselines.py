"""Baselines with the same interface as the model: predict(x, hidden, meta, q_idx) -> betas.

    median   train median of the CpG (what pyaging does for a missing clock CpG)
    knn      mean of the k nearest train samples, distance on the visible CpGs (z-scores)
    ridge    kernel (dual) ridge regression from all visible CpGs to the hidden ones:
             one n_train x n_train linear kernel, so 450K inputs cost little. lambda is chosen
             on the validation split. No metadata.

All of them use every measured CpG of the universe as input (no input set). Unmeasured values
are set to the train mean (z = 0).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Data, from_z, to_z  # noqa: E402

CHUNK = 20_000
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_LAMBDA_CPGS = 5_000


class Median:
    name = "median"

    def __init__(self, data: Data):
        med = data.cpg["median"].to_numpy(np.float32)
        self.med = np.where(np.isnan(med), data.mean, med)

    def predict(self, x, hidden, meta, q_idx):
        return np.tile(self.med[q_idx], (len(x), 1))


class _Kernel:
    """Train z-scores and linear kernels restricted to the visible CpGs of a scenario."""

    def __init__(self, data: Data):
        self.mean, self.sdz = data.mean, data.sdz
        self.observed = data.cpg["n_obs"].to_numpy() > 0
        tr, va = data.rows("train"), data.rows("val")
        self.z_tr = np.nan_to_num(to_z(data.X[tr], self.mean, self.sdz))
        self.z_va = to_z(data.X[va], self.mean, self.sdz)        # NaN kept: targets
        self._cache = {}

    def z(self, x):
        return np.nan_to_num(to_z(x, self.mean, self.sdz))

    def visible(self, hidden):
        return ~hidden & self.observed

    def cross(self, a, b, vis):
        """a @ b.T over the visible CpGs, by chunks (a, b: samples x universe z-scores)."""
        out = np.zeros((len(a), len(b)), dtype=np.float64)
        for c in range(0, a.shape[1], CHUNK):
            v = vis[c:c + CHUNK]
            if v.any():
                out += a[:, c:c + CHUNK][:, v] @ b[:, c:c + CHUNK][:, v].T
        return out

    def sqnorm(self, a, vis):
        out = np.zeros(len(a))
        for c in range(0, a.shape[1], CHUNK):
            v = vis[c:c + CHUNK]
            out += (a[:, c:c + CHUNK][:, v].astype(np.float64) ** 2).sum(1)
        return out


class KNN(_Kernel):
    name = "knn"

    def __init__(self, data: Data, k: int = 10):
        super().__init__(data)
        self.k = k

    def predict(self, x, hidden, meta, q_idx):
        vis = self.visible(hidden)
        key = hidden.tobytes()
        if key not in self._cache:
            self._cache = {key: self.sqnorm(self.z_tr, vis)}
        n_tr = self._cache[key]
        z = self.z(x)
        d2 = self.sqnorm(z, vis)[:, None] + n_tr[None] - 2 * self.cross(z, self.z_tr, vis)
        nn = np.argsort(d2, axis=1)[:, :self.k]
        out = np.empty((len(x), len(q_idx)), dtype=np.float32)
        for c in range(0, len(q_idx), CHUNK):
            q = q_idx[c:c + CHUNK]
            pred = self.z_tr[:, q][nn].mean(axis=1)
            out[:, c:c + CHUNK] = from_z(pred, self.mean[q], self.sdz[q])
        return out


class Ridge(_Kernel):
    name = "ridge"

    def kernel(self, a, b, vis):
        return self.cross(a, b, vis) / max(vis.sum(), 1)

    def fit(self, hidden):
        key = hidden.tobytes()
        if key in self._cache:
            return self._cache[key]
        vis = self.visible(hidden)
        k_tr = self.kernel(self.z_tr, self.z_tr, vis)
        evals, evecs = np.linalg.eigh(k_tr)

        # lambda on the validation split: hidden CpGs measured in validation
        rng = np.random.default_rng(0)
        cand = np.flatnonzero(hidden & self.observed)
        cols = rng.choice(cand, size=min(N_LAMBDA_CPGS, len(cand)), replace=False)
        k_va = self.kernel(np.nan_to_num(self.z_va), self.z_tr, vis)
        y_tr, y_va = self.z_tr[:, cols], self.z_va[:, cols]
        proj = evecs.T @ y_tr
        errs = []
        for lam in LAMBDAS:
            pred = k_va @ (evecs @ (proj / (evals + lam)[:, None]))
            errs.append(np.nanmean((pred - y_va) ** 2))
        lam = LAMBDAS[int(np.argmin(errs))]
        p = evecs @ np.diag(1.0 / (evals + lam)) @ evecs.T          # (K + lambda I)^-1
        self._cache = {key: (vis, p, lam)}
        print(f"    {self.name}: lambda {lam} (val z-mse {min(errs):.4f})", flush=True)
        return self._cache[key]

    def predict(self, x, hidden, meta, q_idx):
        vis, p, _ = self.fit(hidden)
        k = self.kernel(self.z(x), self.z_tr, vis)
        w = k @ p                                                     # (n, n_train)
        out = np.empty((len(x), len(q_idx)), dtype=np.float32)
        for c in range(0, len(q_idx), CHUNK):
            q = q_idx[c:c + CHUNK]
            out[:, c:c + CHUNK] = from_z(w @ self.z_tr[:, q], self.mean[q], self.sdz[q])
        return out


def make_baseline(name: str, data: Data):
    if name == "median":
        return Median(data)
    if name == "knn":
        return KNN(data)
    if name == "ridge":
        return Ridge(data)
    raise ValueError(f"unknown baseline {name!r}")
