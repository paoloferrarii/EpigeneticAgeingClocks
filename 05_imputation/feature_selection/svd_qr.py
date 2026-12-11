"""Method 4 (Bonus) — SVD Leverage Scores (alpha=0,1) and Multi-Round Deflated Pivoted QR."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .clustering import compute_or_load_svd
from .common import (
    DEFAULT_MAX_NA,
    TimingLogger,
    TrainBundle,
    build_full_ranking,
    reset_gpu_peak,
    write_ranking,
)


@torch.no_grad()
def _qr_round(A_init: torch.Tensor, n_pick: int, refresh: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Column-pivoted Modified Gram-Schmidt with single DGKS reorthogonalization."""
    r, n = A_init.shape
    steps = min(n_pick, r, n)
    A = A_init.clone()
    Q = torch.empty((r, steps), dtype=torch.float32, device=A.device)
    norms2 = (A * A).sum(dim=0)
    used = torch.zeros(n, dtype=torch.bool, device=A.device)
    picks, psc, qk = [], [], 0

    for s in range(steps):
        if s > 0 and s % refresh == 0:
            norms2 = (A * A).sum(dim=0).masked_fill(used, -1.0)
        p = int(torch.argmax(norms2))
        if float(norms2[p]) <= 1e-12:
            break
        used[p], norms2[p] = True, -1.0
        v = A[:, p].clone()
        if qk > 0:
            Qk = Q[:, :qk]
            v = v - Qk @ (Qk.T @ v)
        vn = float(torch.linalg.norm(v))
        if vn <= 1e-7:
            continue
        q = v / vn
        Q[:, qk] = q
        qk += 1
        picks.append(p)
        psc.append(vn)
        proj = q @ A
        A.addr_(q, proj, alpha=-1.0)
        norms2 = (norms2 - proj * proj).clamp(min=0.0).masked_fill(used, -1.0)
    return np.asarray(picks, np.int64), np.asarray(psc, np.float64)


@torch.no_grad()
def _deflated_qr(M: np.ndarray, k_sel: int, dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    n_cand, r = M.shape
    k_eff = min(k_sel, n_cand)
    rem = np.arange(n_cand, dtype=np.int64)
    chosen, scores, done = [], [], 0
    while done < k_eff and len(rem):
        loc, vn = _qr_round(torch.as_tensor(M[rem].T, dtype=torch.float32, device=dev), min(r, k_eff - done, len(rem)))
        if not len(loc):
            break
        chosen.append(rem[loc])
        scores.append(vn + float(k_eff - done))
        keep = np.ones(len(rem), dtype=bool)
        keep[loc] = False
        rem, done = rem[keep], done + len(loc)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    return (np.concatenate(chosen), np.concatenate(scores)) if chosen else (np.empty(0, np.int64), np.empty(0, np.float64))


def run_svd_methods(
    bundle: TrainBundle,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    svd_cache: Path,
    max_na: float = DEFAULT_MAX_NA,
    svd_rank: int = 1_000,
    k_select: int = 50_000,
) -> dict[str, pd.DataFrame]:
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx, S, V = compute_or_load_svd(bundle, cand, svd_rank, svd_cache, dev)
    t_prep = time.perf_counter() - t0
    out = {}

    lev0 = (V.astype(np.float64) ** 2).sum(axis=1)
    lev1 = ((V.astype(np.float64) * S.astype(np.float64)[None, :]) ** 2).sum(axis=1)
    for i, (name, lev) in enumerate([("svd_leverage_a0", lev0), ("svd_leverage_a1", lev1)]):
        t1 = time.perf_counter()
        df = build_full_ranking(bundle.cpg, cand, scores=lev)
        write_ranking(df, out_dir / f"{name}.tsv")
        timings.record(name, t_prep if i == 0 else 0.0, 0.0, time.perf_counter() - t1, torch.device("cpu"), int(cand.sum()), f"r={V.shape[1]}")
        out[name] = df

    for name, mat in [("svd_qr", V), ("svd_qr_weighted", V * S[None, :])]:
        reset_gpu_peak(dev)
        t1 = time.perf_counter()
        loc, lsc = _deflated_qr(mat, k_select, dev)
        mask = np.zeros(len(cand_idx), dtype=bool)
        mask[loc] = True
        rem = np.flatnonzero(~mask)
        rem = rem[np.argsort(-lev1[rem], kind="mergesort")]
        df = build_full_ranking(
            bundle.cpg, cand,
            cand_order=np.concatenate([cand_idx[loc], cand_idx[rem]]),
            ordered_scores=np.concatenate([lsc, lev1[rem]]),
        )
        write_ranking(df, out_dir / f"{name}.tsv")
        timings.record(name, 0.0, 0.0, time.perf_counter() - t1, dev, int(cand.sum()), f"r={mat.shape[1]}, k={len(loc)}")
        out[name] = df
    return out
