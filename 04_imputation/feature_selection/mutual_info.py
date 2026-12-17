"""mi_mrmr_diff_lam2.0: informative CpGs that do not repeat each other (mRMR).

    relevance    mean mutual information (MI) with N_ANCHORS reference CpGs, on quantile bins
    redundancy   mean MI with the CpGs already selected, through a Gaussian copula:
                 MI = -0.5 * log(1 - r^2)
At each step the CpG with the highest relevance - LAMBDA * redundancy is selected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import EPS, TrainData

LAMBDA = 2.0            # weight of the redundancy
POOL = 150_000          # mRMR selects among the POOL candidates with the highest relevance
BATCH = 64              # picks between two updates of the redundancy
N_BINS = 8
N_ANCHORS = 5_000
N_SAMPLES = 5_000       # train samples used for the relevance


# --------------------------------------------------------------------------
# RELEVANCE
# --------------------------------------------------------------------------
def reference_cpgs(cpg: pd.DataFrame, n_anchors: int, seed: int) -> np.ndarray:
    """Sample of the measured CpGs, stratified by chromosome, local CpG density and variance."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(cpg["n_obs"].to_numpy(np.int64) > 0)
    if n_anchors >= len(pool):
        return np.sort(pool)
    sd = np.nan_to_num(cpg["sd"].to_numpy(np.float64)[pool], nan=0.0)
    vdec = pd.qcut(pd.Series(sd).rank(method="first"), q=10, labels=False).to_numpy()
    ch = cpg["chrom_idx"].to_numpy(np.int64)[pool]
    dens = np.nan_to_num(cpg["dens_2k"].to_numpy(np.float64)[pool], nan=0.0)
    dbin = np.digitize(dens, [1, 5, 15])
    strata = ch * 100 + dbin * 10 + vdec
    uniq, counts = np.unique(strata, return_counts=True)
    exact = counts * (n_anchors / float(len(pool)))
    alloc = np.minimum(np.floor(exact).astype(np.int64), counts)
    rem = n_anchors - int(alloc.sum())
    if rem > 0:
        alloc[np.argsort(-np.where(alloc < counts, exact - alloc, -1.0))[:rem]] += 1
    chosen = [rng.choice(pool[strata == s], size=int(k), replace=False) for s, k in zip(uniq, alloc) if k > 0]
    return np.sort(np.concatenate(chosen).astype(np.int64))


@torch.no_grad()
def one_hot_bins(x: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
    """One-hot of the quantile bin of every value: x (N, C) -> (N, C * n_bins), all 0 for NaN."""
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
def binned_mi(Hc: torch.Tensor, Ht: torch.Tensor, n_bins: int = N_BINS,
              min_obs: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """MI of every pair of CpGs from their one-hot bins, with the Miller-Madow correction for the
    finite sample, and whether the pair has at least min_obs samples measured in both."""
    nc, nt = Hc.shape[1] // n_bins, Ht.shape[1] // n_bins
    cnt = (Hc.T @ Ht).reshape(nc, n_bins, nt, n_bins).permute(0, 2, 1, 3)
    n_jt = cnt.sum(dim=(-2, -1))
    nx, ny = cnt.sum(dim=-1, keepdim=True), cnt.sum(dim=-2, keepdim=True)
    ratio = (cnt * n_jt[:, :, None, None]).clamp(min=1e-12) / (nx * ny).clamp(min=1.0)
    mi = torch.where(cnt > 0, cnt * torch.log(ratio), 0.0).sum(dim=(-2, -1)) / n_jt.clamp(min=1.0)
    mi_mm = (mi - float((n_bins - 1) ** 2) / (2.0 * n_jt.clamp(min=1.0))).clamp(min=0.0)
    return mi_mm, n_jt >= min_obs


@torch.no_grad()
def relevance(data: TrainData, seed: int, chunk: int = 512, anchor_chunk: int = 1_000) -> np.ndarray:
    """Mean MI of each candidate with the reference CpGs."""
    n, cand, dev = len(data.X), data.candidates, data.device
    rows = np.arange(n)
    if n > N_SAMPLES:
        rows = np.sort(np.random.default_rng(seed).choice(n, size=N_SAMPLES, replace=False))
    anchors = reference_cpgs(data.cpg, N_ANCHORS, seed + 1)
    anchors = anchors[data.sd[anchors] >= EPS]
    total, count = np.zeros(len(cand)), np.zeros(len(cand), np.int64)
    for a in range(0, len(anchors), anchor_chunk):
        ac = anchors[a:a + anchor_chunk]
        Ht, ac_t = one_hot_bins(data.tensor(ac, rows)), torch.as_tensor(ac, device=dev)
        for c in range(0, len(cand), chunk):
            cc = cand[c:c + chunk]
            mi, ok = binned_mi(one_hot_bins(data.tensor(cc, rows)), Ht)
            ok &= torch.as_tensor(cc, device=dev)[:, None] != ac_t[None, :]      # not with itself
            total[c:c + len(cc)] += torch.where(ok, mi, 0.0).sum(dim=1).double().cpu().numpy()
            count[c:c + len(cc)] += ok.sum(dim=1).cpu().numpy()
    return total / np.maximum(count, 1)


# --------------------------------------------------------------------------
# SELECTION
# --------------------------------------------------------------------------
@torch.no_grad()
def normal_scores(data: TrainData, cols: np.ndarray, chunk: int = 4_096) -> torch.Tensor:
    """Ranks of each CpG mapped to a standard normal, centred, missing = 0, norm 1 (samples x
    CpGs): the product of two columns is the correlation of their Gaussian copula."""
    n, dev = len(data.X), data.device
    out = torch.empty((n, len(cols)), dtype=torch.float32, device=dev)
    ar = torch.arange(n, device=dev, dtype=torch.float32)[:, None]
    for a in range(0, len(cols), chunk):
        cc = cols[a:a + chunk]
        x = data.tensor(cc)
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
        out[:, a:a + len(cc)] = torch.where((norm > EPS)[None, :], g / norm.clamp(min=EPS)[None, :], 0.0)
    return out


@torch.no_grad()
def mrmr(G: torch.Tensor, rel: torch.Tensor, k_sel: int) -> tuple[np.ndarray, np.ndarray]:
    """Selects k_sel columns of G (normal_scores), each with the highest
    relevance - LAMBDA * (mean MI with the CpGs already selected).
    The redundancy of the whole pool is updated every BATCH picks; inside a batch it is updated
    only for a short list of the best CpGs."""
    n_pool, dev = G.shape[1], G.device
    k_sel = min(k_sel, n_pool)
    used = torch.zeros(n_pool, dtype=torch.bool, device=dev)
    red_sum = torch.zeros(n_pool, dtype=torch.float32, device=dev)
    chosen, scores_out = np.empty(k_sel, dtype=np.int64), np.empty(k_sel, dtype=np.float64)

    def objective(r: torch.Tensor, rs: torch.Tensor, n_done: int) -> torch.Tensor:
        if n_done == 0:
            return r.clone()
        return r - LAMBDA * (rs / float(n_done))

    done = 0
    while done < k_sel:
        b = min(BATCH, k_sel - done)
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


def rank_mi_mrmr(data: TrainData, depth: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The first `depth` CpGs are selected by mRMR, the others follow by relevance."""
    rel = relevance(data, seed)
    by_rel = np.argsort(-rel, kind="mergesort")
    cand, rel = data.candidates[by_rel], rel[by_rel]
    n_pool = min(POOL, len(cand))
    G = normal_scores(data, cand[:n_pool])
    picks, score = mrmr(G, torch.as_tensor(rel[:n_pool], dtype=torch.float32, device=data.device), depth)
    others = np.setdiff1d(np.arange(len(cand)), picks)
    return np.concatenate([cand[picks], cand[others]]), np.concatenate([score, rel[others]])
