"""Baselines with the same interface as the model: predict(x, hidden, meta, q_idx) -> betas.

    median   train median of the CpG (chunked nanmedian when cpg['median'] is absent, e.g. EWAS)
    knn      mean of the k nearest train samples, distance on the visible CpGs (z-scores)
    ridge    kernel (dual) ridge regression from the visible CpGs to the hidden ones;
             lambda is chosen on the validation split. No metadata.

Keeps train/val betas in float16 without copying the full train matrix into float32, supports
optional input-set restriction (e.g. top50k or tsv:<ranking>:<k>), and uses CUDA when available.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import Data, from_z, to_z  # noqa: E402

CHUNK = 20_000
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_LAMBDA_CPGS = 5_000


class Median:
    name = "median"

    def __init__(self, data: Data):
        if "median" in data.cpg.columns:
            med = data.cpg["median"].to_numpy(np.float32)
            self.med = np.where(np.isnan(med), data.mean, med)
        else:
            tr = data.rows("train")
            n_cpg = data.X.shape[1]
            med = np.empty(n_cpg, dtype=np.float32)
            for c in range(0, n_cpg, CHUNK):
                blk = data.X[tr, c:c + CHUNK].astype(np.float32)
                with np.errstate(all="ignore"):
                    m = np.nanmedian(blk, axis=0)
                med[c:c + CHUNK] = np.where(np.isnan(m), data.mean[c:c + CHUNK], m)
            self.med = med

    def predict(self, x, hidden, meta, q_idx):
        return np.tile(self.med[q_idx], (len(x), 1))


def _row_view_or_idx(X: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Return a zero-copy slice when rows are contiguous, else (X, rows) to avoid 10 GB copies."""
    if len(rows) > 0 and rows[-1] - rows[0] + 1 == len(rows) and np.all(rows == np.arange(rows[0], rows[-1] + 1)):
        return X[rows[0]:rows[-1] + 1], None
    return X, rows


class _Kernel:
    """Chunked float16 -> float32 z-score linear kernels over visible CpGs (GPU if available)."""

    def __init__(self, data: Data, in_mask: np.ndarray | None = None):
        self.mean, self.sdz = data.mean, data.sdz
        self.observed = data.cpg["n_obs"].to_numpy() > 0
        self.in_mask = np.asarray(in_mask, dtype=bool) if in_mask is not None else None
        self.tr_x, self.tr_idx = _row_view_or_idx(data.X, data.rows("train"))
        self.va_x, self.va_idx = _row_view_or_idx(data.X, data.rows("val"))
        self.n_tr = len(self.tr_x) if self.tr_idx is None else len(self.tr_idx)
        self.n_va = len(self.va_x) if self.va_idx is None else len(self.va_idx)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache = {}

    def visible(self, hidden):
        vis = ~hidden & self.observed
        return vis & self.in_mask if self.in_mask is not None else vis

    def _slice_cols(self, x: np.ndarray, row_idx: np.ndarray | None, cols: np.ndarray) -> np.ndarray:
        return x[:, cols] if row_idx is None else x[np.ix_(row_idx, cols)]

    def _z_tensor(self, x: np.ndarray, row_idx: np.ndarray | None, cols: np.ndarray, zero_na: bool = True) -> torch.Tensor:
        raw = torch.as_tensor(self._slice_cols(x, row_idx, cols), dtype=torch.float32, device=self.dev)
        mu = torch.as_tensor(self.mean[cols], dtype=torch.float32, device=self.dev)
        sd = torch.as_tensor(self.sdz[cols], dtype=torch.float32, device=self.dev)
        z = (raw - mu) / sd
        return torch.nan_to_num(z) if zero_na else z

    @torch.no_grad()
    def cross(self, xa, row_a, xb, row_b, vis) -> np.ndarray:
        """Z(xa) @ Z(xb).T over visible CpGs in chunks."""
        cols = np.flatnonzero(vis)
        na = len(xa) if row_a is None else len(row_a)
        nb = len(xb) if row_b is None else len(row_b)
        out = torch.zeros((na, nb), dtype=torch.float32, device=self.dev)
        same = (xa is xb) and (row_a is row_b)
        for a in range(0, len(cols), CHUNK):
            cc = cols[a:a + CHUNK]
            za = self._z_tensor(xa, row_a, cc)
            zb = za if same else self._z_tensor(xb, row_b, cc)
            out.addmm_(za, zb.T)
        res = out.double().cpu().numpy()
        del out
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        return res

    @torch.no_grad()
    def sqnorm(self, xa, row_a, vis) -> np.ndarray:
        cols = np.flatnonzero(vis)
        na = len(xa) if row_a is None else len(row_a)
        out = torch.zeros(na, dtype=torch.float64, device=self.dev)
        for a in range(0, len(cols), CHUNK):
            za = self._z_tensor(xa, row_a, cols[a:a + CHUNK])
            out += za.double().square().sum(dim=1)
        return out.cpu().numpy()


class KNN(_Kernel):
    name = "knn"

    def __init__(self, data: Data, k: int = 10, in_mask: np.ndarray | None = None):
        super().__init__(data, in_mask=in_mask)
        self.k = k

    @torch.no_grad()
    def predict(self, x, hidden, meta, q_idx):
        vis = self.visible(hidden)
        key = vis.tobytes()
        if key not in self._cache:
            self._cache = {key: self.sqnorm(self.tr_x, self.tr_idx, vis)}
        n_tr = self._cache[key]
        d2 = self.sqnorm(x, None, vis)[:, None] + n_tr[None] - 2 * self.cross(x, None, self.tr_x, self.tr_idx, vis)
        nn = np.argsort(d2, axis=1)[:, :self.k]

        # Sparse-like weight matrix (n_query, n_train) avoids allocating (n, k, CHUNK)
        w = torch.zeros((len(x), self.n_tr), dtype=torch.float32, device=self.dev)
        w.scatter_(1, torch.as_tensor(nn, dtype=torch.long, device=self.dev), 1.0 / float(self.k))
        out = np.empty((len(x), len(q_idx)), dtype=np.float32)
        for c in range(0, len(q_idx), CHUNK):
            q = q_idx[c:c + CHUNK]
            pred_z = (w @ self._z_tensor(self.tr_x, self.tr_idx, q)).cpu().numpy()
            out[:, c:c + CHUNK] = from_z(pred_z, self.mean[q], self.sdz[q])
        del w
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        return out


class Ridge(_Kernel):
    name = "ridge"

    def kernel(self, xa, row_a, xb, row_b, vis) -> np.ndarray:
        return self.cross(xa, row_a, xb, row_b, vis) / max(int(vis.sum()), 1)

    @torch.no_grad()
    def fit(self, hidden):
        vis = self.visible(hidden)
        key = vis.tobytes()
        if key in self._cache:
            return self._cache[key]

        k_tr = torch.as_tensor(self.kernel(self.tr_x, self.tr_idx, self.tr_x, self.tr_idx, vis), dtype=torch.float64, device=self.dev)
        evals, evecs = torch.linalg.eigh(0.5 * (k_tr + k_tr.T))
        evals = evals.clamp(min=0.0)
        del k_tr

        rng = np.random.default_rng(0)
        cand = np.flatnonzero(~vis & self.observed)
        cols = rng.choice(cand, size=min(N_LAMBDA_CPGS, len(cand)), replace=False)
        k_va = torch.as_tensor(self.kernel(self.va_x, self.va_idx, self.tr_x, self.tr_idx, vis), dtype=torch.float64, device=self.dev)
        y_tr = self._z_tensor(self.tr_x, self.tr_idx, cols, zero_na=True).double()
        y_va = self._z_tensor(self.va_x, self.va_idx, cols, zero_na=False).double()
        ok = ~torch.isnan(y_va)
        proj = evecs.T @ y_tr
        k_va_e = k_va @ evecs
        errs = []
        for lam in LAMBDAS:
            pred = k_va_e @ (proj / (evals + lam)[:, None])
            mse = float(((pred - torch.nan_to_num(y_va)).square() * ok.double()).sum() / ok.sum().clamp(min=1))
            errs.append(mse)
        lam = LAMBDAS[int(np.argmin(errs))]
        p = ((evecs * (1.0 / (evals + lam))[None, :]) @ evecs.T).float().cpu().numpy()
        del evals, evecs, k_va, y_tr, y_va, proj, k_va_e
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        self._cache = {key: (vis, p, lam)}
        print(f"    {self.name}: lambda {lam} (val z-mse {min(errs):.4f})", flush=True)
        return self._cache[key]

    @torch.no_grad()
    def predict(self, x, hidden, meta, q_idx):
        vis, p, _ = self.fit(hidden)
        k = torch.as_tensor(self.kernel(x, None, self.tr_x, self.tr_idx, vis), dtype=torch.float32, device=self.dev)
        w = k @ torch.as_tensor(p, dtype=torch.float32, device=self.dev)
        del k
        out = np.empty((len(x), len(q_idx)), dtype=np.float32)
        for c in range(0, len(q_idx), CHUNK):
            q = q_idx[c:c + CHUNK]
            pred_z = (w @ self._z_tensor(self.tr_x, self.tr_idx, q)).cpu().numpy()
            out[:, c:c + CHUNK] = from_z(pred_z, self.mean[q], self.sdz[q])
        del w
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        return out


def make_baseline(name: str, data: Data, in_mask: np.ndarray | None = None):
    if name == "median":
        return Median(data)
    if name == "knn":
        return KNN(data, in_mask=in_mask)
    if name == "ridge":
        return Ridge(data, in_mask=in_mask)
    raise ValueError(f"unknown baseline {name!r}")
