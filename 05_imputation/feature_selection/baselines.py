"""Method 1 — Baselines: variance, variance_na20, exact mean_r2, and pairwise-complete mean_abs_r."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import (
    DEFAULT_MAX_NA,
    MIN_SD_EPS,
    TimingLogger,
    TrainBundle,
    build_full_ranking,
    reset_gpu_peak,
    stratified_anchor_indices,
    write_ranking,
)


def run_variance(bundle: TrainBundle, out_dir: Path, timings: TimingLogger, max_na: float | None = None, name: str = "variance") -> pd.DataFrame:
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    t_prep = time.perf_counter() - t0
    t1 = time.perf_counter()
    var = bundle.sd.astype(np.float64) ** 2
    t_score = time.perf_counter() - t1
    t2 = time.perf_counter()
    df = build_full_ranking(bundle.cpg, cand, scores=var)
    t_sel = time.perf_counter() - t2
    write_ranking(df, out_dir / f"{name}.tsv")
    timings.record(name, t_prep, t_score, t_sel, torch.device("cpu"), int(cand.sum()), f"max_na={max_na}")
    return df


@torch.no_grad()
def run_mean_r2(bundle: TrainBundle, out_dir: Path, timings: TimingLogger, dev: torch.device, max_na: float = DEFAULT_MAX_NA, chunk: int = 16_384, name: str = "mean_r2") -> pd.DataFrame:
    """Exact mean r^2 over all observed CpGs via G = Z_tilde @ Z_tilde.T (N_train x N_train)."""
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    obs = np.flatnonzero(bundle.observed_mask & (bundle.sd >= MIN_SD_EPS))
    cand_idx = np.flatnonzero(cand)
    G = torch.zeros((bundle.n_train, bundle.n_train), dtype=torch.float32, device=dev)
    for a in range(0, len(obs), chunk):
        Z = bundle.standardized_chunk(obs[a:a + chunk], dev, unit_norm=True)
        G.addmm_(Z, Z.T)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    scores = np.full(bundle.n_cpg, np.nan, dtype=np.float64)
    denom = float(max(len(obs) - 1, 1))
    for a in range(0, len(cand_idx), chunk):
        cols = cand_idx[a:a + chunk]
        Z = bundle.standardized_chunk(cols, dev, unit_norm=True)
        scores[cols] = (((Z * (G @ Z)).sum(dim=0) - 1.0).clamp(min=0.0) / denom).cpu().numpy()
    del G
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    t_score = time.perf_counter() - t1

    t2 = time.perf_counter()
    df = build_full_ranking(bundle.cpg, cand, scores=scores)
    t_sel = time.perf_counter() - t2
    write_ranking(df, out_dir / f"{name}.tsv")
    timings.record(name, t_prep, t_score, t_sel, dev, int(cand.sum()), f"targets={len(obs)}, max_na={max_na}")
    return df


@torch.no_grad()
def run_mean_abs_r(
    bundle: TrainBundle,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    max_na: float = DEFAULT_MAX_NA,
    n_anchors: int = 10_000,
    cand_chunk: int = 4_096,
    anchor_chunk: int = 5_000,
    min_obs: int = 20,
    seed: int = 0,
    name: str = "mean_abs_r",
) -> pd.DataFrame:
    """Exact pairwise-complete mean |r| against M stratified anchors (centered before squaring)."""
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx = np.flatnonzero(cand)
    anc = stratified_anchor_indices(bundle.cpg, n_anchors, seed=seed)
    anc = anc[bundle.sd[anc] >= MIN_SD_EPS]
    mu_all = bundle.mean
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    sum_r, cnt = np.zeros(len(cand_idx), dtype=np.float64), np.zeros(len(cand_idx), dtype=np.int64)
    for a in range(0, len(anc), anchor_chunk):
        ac = anc[a:a + anchor_chunk]
        raw_t = torch.as_tensor(bundle.X_train[:, ac], dtype=torch.float32, device=dev)
        Mt = (~torch.isnan(raw_t)).float()
        Xt = torch.where(Mt > 0, raw_t - torch.as_tensor(mu_all[ac], device=dev), 0.0)
        X2t, ac_t = Xt * Xt, torch.as_tensor(ac, dtype=torch.int64, device=dev)
        del raw_t
        for c in range(0, len(cand_idx), cand_chunk):
            cc = cand_idx[c:c + cand_chunk]
            raw_c = torch.as_tensor(bundle.X_train[:, cc], dtype=torch.float32, device=dev)
            Mc = (~torch.isnan(raw_c)).float()
            Xc = torch.where(Mc > 0, raw_c - torch.as_tensor(mu_all[cc], device=dev), 0.0)
            X2c = Xc * Xc
            del raw_c
            n_jt = Mc.T @ Mt
            inv_n = 1.0 / n_jt.clamp(min=1.0)
            sx, sy = Xc.T @ Mt, Mc.T @ Xt
            cov = Xc.T @ Xt - sx * sy * inv_n
            vx = (X2c.T @ Mt - sx * sx * inv_n).clamp(min=0.0)
            vy = (Mc.T @ X2t - sy * sy * inv_n).clamp(min=0.0)
            denom = torch.sqrt(vx * vy)
            ok = (n_jt >= min_obs) & (denom > 1e-12) & (torch.as_tensor(cc, device=dev)[:, None] != ac_t[None, :])
            r = torch.where(ok, (cov.abs() / denom.clamp(min=1e-12)).clamp(max=1.0), 0.0)
            sum_r[c:c + len(cc)] += r.sum(dim=1).double().cpu().numpy()
            cnt[c:c + len(cc)] += ok.sum(dim=1).cpu().numpy()
        del Mt, Xt, X2t
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    scores = np.full(bundle.n_cpg, np.nan, dtype=np.float64)
    scores[cand_idx] = np.where(cnt > 0, sum_r / np.maximum(cnt, 1), 0.0)
    t_score = time.perf_counter() - t1

    t2 = time.perf_counter()
    df = build_full_ranking(bundle.cpg, cand, scores=scores)
    t_sel = time.perf_counter() - t2
    write_ranking(df, out_dir / f"{name}.tsv")
    timings.record(name, t_prep, t_score, t_sel, dev, int(cand.sum()), f"anchors={len(anc)}, max_na={max_na}")
    return df
