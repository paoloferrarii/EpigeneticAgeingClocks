"""Shared kernel-ridge pieces: Spectral (batch baselines) and Ridge (per-sample / downstream)."""
from __future__ import annotations

import numpy as np
import torch

from data import from_z

CHUNK = 4096
LAMBDAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
N_LAMBDA_CPGS = 5_000


class Spectral:
    """Eigendecomposition of the train linear kernel K = Z Z^T / n_visible.

    Kernel ridge is a filter on the eigenvalues s:
    prediction = k(x) V diag(f(s)) V^T Y, with f = 1 / (s + lambda).
    """

    def __init__(self, k_tr):
        s, v = np.linalg.eigh(k_tr)
        self.s, self.v = np.clip(s, 0.0, None), v.astype(np.float32)

    def project(self, k_x):
        """k(x) V for the rows of the cross kernel k_x (n x n_train)."""
        return k_x.astype(np.float32) @ self.v

    def filt(self, lam):
        return (1.0 / (self.s + lam)).astype(np.float32)


def _row_view_or_idx(X, rows):
    if (
        len(rows) > 0
        and rows[-1] - rows[0] + 1 == len(rows)
        and np.all(rows == np.arange(rows[0], rows[-1] + 1))
    ):
        return X[rows[0]:rows[-1] + 1], None
    return X, rows


class _Kernel:
    """Chunked z-score linear kernels over visible CpGs (GPU if available)."""

    def __init__(self, data, in_mask=None):
        self.mean, self.sdz = data.mean, data.sdz
        self.observed = data.cpg["n_obs"].to_numpy() > 0
        self.in_mask = np.asarray(in_mask, dtype=bool) if in_mask is not None else None
        self.tr_x, self.tr_idx = _row_view_or_idx(data.X, data.rows("train"))
        self.va_x, self.va_idx = _row_view_or_idx(data.X, data.rows("val"))
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache = {}

    def visible(self, hidden):
        vis = ~hidden & self.observed
        return vis & self.in_mask if self.in_mask is not None else vis

    def _slice_cols(self, x, row_idx, cols):
        return x[:, cols] if row_idx is None else x[np.ix_(row_idx, cols)]

    def _z_tensor(self, x, row_idx, cols, zero_na=True):
        raw = torch.as_tensor(self._slice_cols(x, row_idx, cols), dtype=torch.float32, device=self.dev)
        mu = torch.as_tensor(self.mean[cols], dtype=torch.float32, device=self.dev)
        sd = torch.as_tensor(self.sdz[cols], dtype=torch.float32, device=self.dev)
        z = (raw - mu) / sd
        return torch.nan_to_num(z) if zero_na else z

    @torch.no_grad()
    def cross(self, xa, row_a, xb, row_b, vis):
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


class Ridge(_Kernel):
    """Dual kernel ridge from visible CpGs (subclassed by 06_downstream.LeanRidge)."""

    name = "ridge"

    def kernel(self, xa, row_a, xb, row_b, vis):
        return self.cross(xa, row_a, xb, row_b, vis) / max(int(vis.sum()), 1)

    @torch.no_grad()
    def fit(self, hidden):
        vis = self.visible(hidden)
        key = vis.tobytes()
        if key in self._cache:
            return self._cache[key]

        k_tr = torch.as_tensor(
            self.kernel(self.tr_x, self.tr_idx, self.tr_x, self.tr_idx, vis),
            dtype=torch.float64, device=self.dev,
        )
        evals, evecs = torch.linalg.eigh(0.5 * (k_tr + k_tr.T))
        evals = evals.clamp(min=0.0)
        del k_tr

        cand = np.flatnonzero(~vis & self.observed)
        cols = np.random.default_rng(0).choice(
            cand, size=min(N_LAMBDA_CPGS, len(cand)), replace=False
        )
        k_va = torch.as_tensor(
            self.kernel(self.va_x, self.va_idx, self.tr_x, self.tr_idx, vis),
            dtype=torch.float64, device=self.dev,
        )
        y_tr = self._z_tensor(self.tr_x, self.tr_idx, cols, zero_na=True).double()
        y_va = self._z_tensor(self.va_x, self.va_idx, cols, zero_na=False).double()
        ok = ~torch.isnan(y_va)
        proj = evecs.T @ y_tr
        k_va_e = k_va @ evecs
        errs = []
        for lam in LAMBDAS:
            pred = k_va_e @ (proj / (evals + lam)[:, None])
            mse = float(
                ((pred - torch.nan_to_num(y_va)).square() * ok.double()).sum()
                / ok.sum().clamp(min=1)
            )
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
        k = torch.as_tensor(
            self.kernel(x, None, self.tr_x, self.tr_idx, vis),
            dtype=torch.float32, device=self.dev,
        )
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
