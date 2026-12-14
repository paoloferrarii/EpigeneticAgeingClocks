"""Method 2 — GPU Quantile-Binned MI Relevance + Batched Gaussian-Copula mRMR."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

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


def _sample_rows(n_train: int, n_samples: int, seed: int) -> np.ndarray:
    if n_samples <= 0 or n_samples >= n_train:
        return np.arange(n_train, dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(n_train, size=n_samples, replace=False).astype(np.int64))


@torch.no_grad()
def _onehot_quantile_bins(x: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Quantile-bin observed entries of x (N, C) into B bins (-1 for NaN) -> (N, C * B) float32."""
    valid = ~torch.isnan(x)
    n_obs = valid.sum(dim=0).clamp(min=1)
    sorted_v, _ = torch.sort(torch.where(valid, x, torch.full_like(x, float("inf"))), dim=0)
    fracs = torch.arange(1, n_bins, device=x.device, dtype=torch.float32) / float(n_bins)
    pos = ((n_obs.float()[None, :] - 1.0) * fracs[:, None]).long().clamp(0, max(x.shape[0] - 1, 0))
    edges = torch.gather(sorted_v, 0, pos)
    bins = (x.unsqueeze(-1) > edges.T.unsqueeze(0)).sum(dim=-1)
    oh = F.one_hot(bins.clamp(0, n_bins - 1), num_classes=n_bins).float() * valid.float().unsqueeze(-1)
    return oh.reshape(x.shape[0], x.shape[1] * n_bins)


@torch.no_grad()
def _binned_mi_mm(Hc: torch.Tensor, Ht: torch.Tensor, nc: int, nt: int, n_bins: int, min_obs: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pairwise Miller-Madow MI (nc, nt) and validity mask from one-hot bin matrices."""
    cnt = (Hc.T @ Ht).reshape(nc, n_bins, nt, n_bins).permute(0, 2, 1, 3)
    n_jt = cnt.sum(dim=(-2, -1))
    nx, ny = cnt.sum(dim=-1, keepdim=True), cnt.sum(dim=-2, keepdim=True)
    ratio = (cnt * n_jt[:, :, None, None]).clamp(min=1e-12) / (nx * ny).clamp(min=1.0)
    mi = torch.where(cnt > 0, cnt * torch.log(ratio), 0.0).sum(dim=(-2, -1)) / n_jt.clamp(min=1.0)
    mi_mm = (mi - float((n_bins - 1) ** 2) / (2.0 * n_jt.clamp(min=1.0))).clamp(min=0.0)
    return mi_mm, n_jt >= min_obs


@torch.no_grad()
def run_mi_relevance(
    bundle: TrainBundle,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    max_na: float = DEFAULT_MAX_NA,
    n_bins: int = 8,
    n_anchors: int = 5_000,
    n_mi_samples: int = 5_000,
    cand_chunk: int = 512,
    anchor_chunk: int = 1_000,
    seed: int = 0,
    name: str = "mi_relevance",
) -> tuple[pd.DataFrame, np.ndarray]:
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx = np.flatnonzero(cand)
    rows = _sample_rows(bundle.n_train, n_mi_samples, seed)
    anc = stratified_anchor_indices(bundle.cpg, n_anchors, seed=seed + 1)
    anc = anc[bundle.sd[anc] >= MIN_SD_EPS]
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    sum_mi, cnt = np.zeros(len(cand_idx), dtype=np.float64), np.zeros(len(cand_idx), dtype=np.int64)
    for a in range(0, len(anc), anchor_chunk):
        ac = anc[a:a + anchor_chunk]
        Ht = _onehot_quantile_bins(torch.as_tensor(bundle.X_train[np.ix_(rows, ac)], dtype=torch.float32, device=dev), n_bins)
        ac_t = torch.as_tensor(ac, dtype=torch.int64, device=dev)
        for c in range(0, len(cand_idx), cand_chunk):
            cc = cand_idx[c:c + cand_chunk]
            Hc = _onehot_quantile_bins(torch.as_tensor(bundle.X_train[np.ix_(rows, cc)], dtype=torch.float32, device=dev), n_bins)
            mi_mm, ok = _binned_mi_mm(Hc, Ht, len(cc), len(ac), n_bins)
            ok &= torch.as_tensor(cc, dtype=torch.int64, device=dev)[:, None] != ac_t[None, :]
            sum_mi[c:c + len(cc)] += torch.where(ok, mi_mm, 0.0).sum(dim=1).double().cpu().numpy()
            cnt[c:c + len(cc)] += ok.sum(dim=1).cpu().numpy()
        del Ht
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    rel = np.full(bundle.n_cpg, np.nan, dtype=np.float64)
    rel[cand_idx] = np.where(cnt > 0, sum_mi / np.maximum(cnt, 1), 0.0)
    t_score = time.perf_counter() - t1

    t2 = time.perf_counter()
    df = build_full_ranking(bundle.cpg, cand, scores=rel)
    t_sel = time.perf_counter() - t2
    write_ranking(df, out_dir / f"{name}.tsv")
    timings.record(name, t_prep, t_score, t_sel, dev, int(cand.sum()), f"B={n_bins}, anchors={len(anc)}, N_mi={len(rows)}")
    return df, rel


@torch.no_grad()
def _normal_scores(bundle: TrainBundle, cols: np.ndarray, dev: torch.device, chunk: int = 4_096) -> torch.Tensor:
    """Exact midrank van der Waerden normal-scores transform -> unit-L2 (N_train, C) float32."""
    n = bundle.n_train
    out = torch.empty((n, len(cols)), dtype=torch.float32, device=dev)
    ar = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
    for a in range(0, len(cols), chunk):
        cc = cols[a:a + chunk]
        x = torch.as_tensor(bundle.X_train[:, cc], dtype=torch.float32, device=dev)
        ok = ~torch.isnan(x)
        n_obs = ok.sum(dim=0).clamp(min=1).float()
        inf = torch.full_like(x, float("inf"))
        _, o1 = torch.sort(torch.where(ok, x, inf), dim=0, stable=True)
        _, o2 = torch.sort(torch.where(ok, -x, inf), dim=0, stable=True)
        r1, r2 = torch.empty_like(x), torch.empty_like(x)
        r1.scatter_(0, o1, ar.expand_as(x))
        r2.scatter_(0, o2, ar.expand_as(x))
        u = ((0.5 * (r1 + n_obs[None, :] - 1.0 - r2) + 1.0) / (n_obs[None, :] + 1.0)).clamp(1e-6, 1.0 - 1e-6)
        g = torch.where(ok, torch.special.ndtri(u), 0.0)
        g = torch.where(ok, g - (g.sum(dim=0) / n_obs)[None, :], 0.0)
        norm = torch.linalg.norm(g, dim=0)
        out[:, a:a + len(cc)] = torch.where((norm > MIN_SD_EPS)[None, :], g / norm.clamp(min=MIN_SD_EPS)[None, :], 0.0)
    return out


@torch.no_grad()
def _copula_agreement(bundle: TrainBundle, pool_cols: np.ndarray, G: torch.Tensor, dev: torch.device, n_bins: int, n_mi_samples: int, seed: int) -> float:
    m = min(500, len(pool_cols))
    if m < 5:
        return float("nan")
    loc = np.sort(np.random.default_rng(seed + 99).choice(len(pool_cols), size=m, replace=False))
    rows = _sample_rows(bundle.n_train, n_mi_samples, seed)
    H = _onehot_quantile_bins(torch.as_tensor(bundle.X_train[np.ix_(rows, pool_cols[loc])], dtype=torch.float32, device=dev), n_bins)
    mi_h, ok = _binned_mi_mm(H, H, m, m, n_bins)
    Gs = G[:, torch.as_tensor(loc, dtype=torch.long, device=dev)]
    rho = (Gs.T @ Gs).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    mi_c = -0.5 * torch.log1p(-rho * rho)
    tri = torch.triu(torch.ones((m, m), dtype=torch.bool, device=dev), diagonal=1) & ok
    r = float(spearmanr(mi_h[tri].cpu().numpy(), mi_c[tri].cpu().numpy()).statistic) if int(tri.sum()) >= 10 else float("nan")
    print(f"[mi_mrmr] copula vs binned MI ({m} CpGs): Spearman r = {r:.4f}", flush=True)
    return r


@torch.no_grad()
def _batched_mrmr(G: torch.Tensor, rel: torch.Tensor, k_sel: int, b_size: int, mode: str, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Mini-batched mRMR selecting b mutually non-redundant CpGs per GPU redundancy update."""
    n_pool, dev = G.shape[1], G.device
    k_sel = min(k_sel, n_pool)
    used = torch.zeros(n_pool, dtype=torch.bool, device=dev)
    red_sum = torch.zeros(n_pool, dtype=torch.float32, device=dev)
    chosen, scores_out = np.empty(k_sel, dtype=np.int64), np.empty(k_sel, dtype=np.float64)

    def objective(r: torch.Tensor, rs: torch.Tensor, n_done: int) -> torch.Tensor:
        if n_done == 0:
            return r.clone()
        rm = rs / float(n_done)
        return (r - lam * rm) if mode == "diff" else (r / (1e-6 + lam * rm))

    done = 0
    while done < k_sel:
        b = min(b_size, k_sel - done)
        sc = objective(rel, red_sum, done).masked_fill(used, float("-inf"))
        _, short = torch.topk(sc, k=min(max(4 * b, b), n_pool - done))
        Gs = G[:, short]
        rho_s = (Gs.T @ Gs).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        mi_s = -0.5 * torch.log1p(-rho_s * rho_s)
        l_rel, l_red = rel[short], red_sum[short].clone()
        l_used = torch.zeros(len(short), dtype=torch.bool, device=dev)
        picks, p_sc = [], []
        for step in range(b):
            lsc = objective(l_rel, l_red, done + step).masked_fill(l_used, float("-inf"))
            j = int(torch.argmax(lsc))
            l_used[j] = True
            picks.append(int(short[j]))
            p_sc.append(float(lsc[j]))
            l_red += mi_s[:, j]

        pt = torch.as_tensor(picks, dtype=torch.long, device=dev)
        used[pt] = True
        chosen[done:done + b], scores_out[done:done + b] = picks, p_sc
        done += b
        if done < k_sel:
            rho = (G.T @ G[:, pt]).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            red_sum += (-0.5 * torch.log1p(-rho * rho)).sum(dim=1)
    return chosen, scores_out


@torch.no_grad()
def run_mi_mrmr(
    bundle: TrainBundle,
    rel_scores: np.ndarray,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    max_na: float = DEFAULT_MAX_NA,
    pool_size: int = 150_000,
    k_select: int = 100_000,
    batch_size: int = 64,
    n_bins: int = 8,
    n_mi_samples: int = 5_000,
    variants: list[tuple[str, str, float]] | None = None,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    variants = variants or [
        ("mi_mrmr", "diff", 1.0),
        ("mi_mrmr_diff_lam0.5", "diff", 0.5),
        ("mi_mrmr_diff_lam2.0", "diff", 2.0),
        ("mi_mrmr_quot", "quot", 1.0),
    ]
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx = np.flatnonzero(cand)
    order = np.argsort(-np.nan_to_num(rel_scores[cand_idx], nan=-np.inf), kind="mergesort")
    scand, srel = cand_idx[order], np.nan_to_num(rel_scores[cand_idx], nan=-np.inf)[order]
    n_pool = min(pool_size, len(scand))
    pool_cols, rest_cols, rest_rel = scand[:n_pool], scand[n_pool:], srel[n_pool:]

    G = _normal_scores(bundle, pool_cols, dev)
    rel_t = torch.as_tensor(srel[:n_pool], dtype=torch.float32, device=dev)
    r_cop = _copula_agreement(bundle, pool_cols, G, dev, n_bins, n_mi_samples, seed)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_prep = time.perf_counter() - t0

    out = {}
    for i, (name, mode, lam) in enumerate(variants):
        t1 = time.perf_counter()
        loc, lsc = _batched_mrmr(G, rel_t, min(k_select, n_pool), batch_size, mode, lam)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_sel = time.perf_counter() - t1
        mask = np.zeros(n_pool, dtype=bool)
        mask[loc] = True
        unsel = np.flatnonzero(~mask)
        df = build_full_ranking(
            bundle.cpg, cand,
            cand_order=np.concatenate([pool_cols[loc], pool_cols[unsel], rest_cols]),
            ordered_scores=np.concatenate([lsc, srel[:n_pool][unsel], rest_rel]),
        )
        write_ranking(df, out_dir / f"{name}.tsv")
        timings.record(name, t_prep if i == 0 else 0.0, 0.0, t_sel, dev, int(cand.sum()), f"mode={mode}, lam={lam}, pool={n_pool}, k={len(loc)}, copula_r={r_cop:.3f}")
        out[name] = df

    del G, rel_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out
