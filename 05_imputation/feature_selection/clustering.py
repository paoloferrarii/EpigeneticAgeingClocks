"""Method 3 — Shared Exact SVD + Hybrid Spherical-KMeans/Agglomerative and Genomic Clustering."""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .common import (
    DEFAULT_MAX_NA,
    TimingLogger,
    TrainBundle,
    build_full_ranking,
    reset_gpu_peak,
    write_ranking,
)


@torch.no_grad()
def compute_or_load_svd(
    bundle: TrainBundle,
    cand_mask: np.ndarray,
    rank: int,
    cache_path: Path,
    dev: torch.device,
    chunk: int = 16_384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact truncated SVD of unit-L2 candidate columns via N_train x N_train Gram matrix."""
    cand_idx = np.flatnonzero(cand_mask).astype(np.int64)
    r = min(rank, bundle.n_train, len(cand_idx))
    if cache_path.exists():
        c = np.load(cache_path)
        if int(c["n_train"]) == bundle.n_train and np.array_equal(c["cand_idx"], cand_idx) and len(c["S"]) >= r:
            print(f"[svd] loaded {cache_path} (P={len(cand_idx):,}, r={r})", flush=True)
            return cand_idx, c["S"][:r].astype(np.float32), c["V"][:, :r].astype(np.float32)

    t0 = time.perf_counter()
    G = torch.zeros((bundle.n_train, bundle.n_train), dtype=torch.float32, device=dev)
    for a in range(0, len(cand_idx), chunk):
        Z = bundle.standardized_chunk(cand_idx[a:a + chunk], dev, unit_norm=True)
        G.addmm_(Z, Z.T)
    evals, evecs = torch.linalg.eigh(0.5 * (G.double() + G.double().T))
    del G
    S_t = torch.sqrt(evals.flip(0)[:r].clamp(min=1e-12)).float()
    U_t = evecs.flip(1)[:, :r].float()
    inv_S = 1.0 / S_t
    V_np = np.empty((len(cand_idx), r), dtype=np.float32)
    for a in range(0, len(cand_idx), chunk):
        Z = bundle.standardized_chunk(cand_idx[a:a + chunk], dev, unit_norm=True)
        V_np[a:a + Z.shape[1]] = ((Z.T @ U_t) * inv_S[None, :]).cpu().numpy()
    S_np = S_t.cpu().numpy()
    del U_t, S_t, evals, evecs
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp, n_train=np.int64(bundle.n_train), cand_idx=cand_idx, S=S_np, V=V_np)
    tmp.replace(cache_path)
    print(f"[svd] computed & cached (P={len(cand_idx):,}, r={r}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return cand_idx, S_np, V_np


@torch.no_grad()
def _antipodal_kmeans(U: torch.Tensor, k: int, iters: int = 25, seed: int = 0, chunk: int = 65_536) -> np.ndarray:
    """Sign-invariant GPU spherical K-Means maximizing |u_j . mu_c|."""
    n, d = U.shape
    k = min(k, n)
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cent = U[torch.randperm(n, generator=gen)[:k].to(U.device)].clone()
    cent /= torch.linalg.norm(cent, dim=1, keepdim=True).clamp(min=1e-12)
    labels = torch.zeros(n, dtype=torch.long, device=U.device)
    signs = torch.ones(n, dtype=torch.float32, device=U.device)
    for _ in range(iters):
        for a in range(0, n, chunk):
            dots = U[a:a + chunk] @ cent.T
            best = torch.argmax(dots.abs(), dim=1)
            labels[a:a + chunk] = best
            signs[a:a + chunk] = torch.where(dots.gather(1, best[:, None]).squeeze(1) >= 0, 1.0, -1.0)
        new_c = torch.zeros((k, d), dtype=torch.float32, device=U.device)
        for a in range(0, n, chunk):
            new_c.index_add_(0, labels[a:a + chunk], U[a:a + chunk] * signs[a:a + chunk, None])
        empty = torch.nonzero(torch.bincount(labels, minlength=k) == 0, as_tuple=False).squeeze(1)
        if empty.numel():
            new_c[empty] = U[torch.randint(0, n, (empty.numel(),), generator=gen).to(U.device)]
        cent = new_c / torch.linalg.norm(new_c, dim=1, keepdim=True).clamp(min=1e-12)
    return labels.cpu().numpy().astype(np.int64)


@torch.no_grad()
def _macro_clusters(S: np.ndarray, V: np.ndarray, r_embed: int, n_macro: int, max_size: int, dev: torch.device, seed: int) -> list[np.ndarray]:
    r = min(r_embed, V.shape[1])
    W = V[:, :r] * S[:r][None, :]
    U = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    sgn = np.sign(U[np.arange(len(U)), np.argmax(np.abs(U), axis=1)])
    sgn[sgn == 0] = 1.0
    U_t = torch.as_tensor((U * sgn[:, None]).astype(np.float32), device=dev)

    top = _antipodal_kmeans(U_t, min(n_macro, max(1, len(U) // 50)), seed=seed)
    queue = [np.flatnonzero(top == c) for c in np.unique(top)]
    groups, sp_seed = [], seed + 10_000
    while queue:
        m = queue.pop()
        if len(m) <= max_size:
            groups.append(m)
            continue
        sk = max(2, int(math.ceil(len(m) / (0.65 * max_size))))
        sub = _antipodal_kmeans(U_t[torch.as_tensor(m, device=dev)], sk, iters=20, seed=sp_seed)
        sp_seed += 1
        uniq = np.unique(sub)
        queue.extend(np.array_split(m, sk) if len(uniq) == 1 else [m[sub == sc] for sc in uniq])
    del U_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return groups


def _linkage_one(R: np.ndarray, method: str) -> tuple[np.ndarray | None, np.ndarray]:
    if R.shape[0] <= 1:
        return None, np.empty(0, dtype=np.float64)
    D = np.clip(1.0 - np.abs(R), 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(0.5 * (D + D.T), checks=False), method=method)
    return Z, np.maximum.accumulate(Z[:, 2])


def _global_tau(heights: list[np.ndarray], target_k: int, n_total: int) -> float:
    if target_k >= n_total:
        return 0.0
    if target_k <= len(heights):
        return 1.0
    count = lambda tau: len(heights) + sum(len(h) - int(np.searchsorted(h, tau, side="right")) for h in heights if len(h))  # noqa: E731
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if count(mid) > target_k:
            lo = mid
        else:
            hi = mid
    return lo if abs(count(lo) - target_k) <= abs(count(hi) - target_k) else hi


@torch.no_grad()
def _cluster_and_rank(
    bundle: TrainBundle,
    cand_mask: np.ndarray,
    cand_idx: np.ndarray,
    groups: list[np.ndarray],
    method: str,
    target_k: int,
    var_weighted: bool,
    dev: torch.device,
    n_workers: int = 8,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    R_list = []
    for g in groups:
        if len(g) <= 1:
            R_list.append(np.ones((len(g), len(g)), dtype=np.float32))
        else:
            Z = bundle.standardized_chunk(cand_idx[g], dev, unit_norm=True)
            R = (Z.T @ Z).clamp(-1.0, 1.0)
            R.fill_diagonal_(1.0)
            R_list.append(R.cpu().numpy())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        links = list(ex.map(lambda r: _linkage_one(r, method), R_list))
    t_score = time.perf_counter() - t0

    t1 = time.perf_counter()
    tau = _global_tau([h for _, h in links], target_k, len(cand_idx))
    na_all, var_all = bundle.na_frac.astype(np.float64), bundle.sd.astype(np.float64) ** 2
    rep_c, rep_s, rem_c, rem_s = [], [], [], []

    for g, R, (Z, _) in zip(groups, R_list, links):
        cols = cand_idx[g]
        if len(cols) == 1:
            rep_c.append(int(cols[0]))
            rep_s.append(float(var_all[cols[0]]))
            continue
        labels = np.arange(1, len(cols) + 1) if tau <= 0.0 else fcluster(Z, t=tau, criterion="distance")
        R2, g_na, g_var = R.astype(np.float64) ** 2, na_all[cols], var_all[cols]
        for cl in np.unique(labels):
            mem = np.flatnonzero(labels == cl)
            if len(mem) == 1:
                i0 = int(mem[0])
                rep_c.append(int(cols[i0]))
                rep_s.append(float(g_var[i0]))
                continue
            sub_R2, sub_var, sub_na = R2[np.ix_(mem, mem)], g_var[mem], g_na[mem]
            w = np.maximum(sub_var, 1e-12) if var_weighted else np.ones(len(mem))
            best = int(np.argmax((1.0 - sub_na) * (sub_R2 @ w) / w.sum()))
            rep_c.append(int(cols[mem[best]]))
            rep_s.append(float((sub_R2[best] * sub_var).sum()))
            for p, mi in enumerate(mem):
                if p != best:
                    rem_c.append(int(cols[mi]))
                    rem_s.append(float((1.0 - sub_na[p]) * sub_var[p] * max(0.0, 1.0 - sub_R2[best, p])))

    rep_c, rep_s = np.asarray(rep_c, np.int64), np.asarray(rep_s, np.float64)
    ro = np.argsort(-rep_s, kind="mergesort")
    rem_c, rem_s = np.asarray(rem_c, np.int64), np.asarray(rem_s, np.float64)
    mo = np.argsort(-rem_s, kind="mergesort") if len(rem_c) else np.empty(0, np.int64)
    df = build_full_ranking(
        bundle.cpg, cand_mask,
        cand_order=np.concatenate([rep_c[ro], rem_c[mo]]),
        ordered_scores=np.concatenate([rep_s[ro], rem_s[mo]]),
    )
    return df, {"tau": tau, "K": len(rep_c), "G": len(groups), "score_s": t_score, "sel_s": time.perf_counter() - t1}


def run_cluster_hybrid(
    bundle: TrainBundle,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    svd_cache: Path,
    max_na: float = DEFAULT_MAX_NA,
    svd_rank: int = 1_000,
    r_embed: int = 256,
    n_macro: int = 400,
    max_macro_size: int = 4_000,
    target_k: int = 50_000,
    linkages: tuple[str, ...] = ("average", "complete"),
    seed: int = 0,
    n_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx, S, V = compute_or_load_svd(bundle, cand, svd_rank, svd_cache, dev)
    groups = _macro_clusters(S, V, r_embed, n_macro, max_macro_size, dev, seed)
    t_prep = time.perf_counter() - t0
    print(f"[cluster_hybrid] {len(groups)} macro-clusters (max {max(len(g) for g in groups):,})", flush=True)

    out = {}
    for i, l_meth in enumerate(linkages):
        name = "cluster_hybrid" if l_meth == "average" else f"cluster_hybrid_{l_meth}"
        df, m = _cluster_and_rank(bundle, cand, cand_idx, groups, l_meth, target_k, True, dev, n_workers)
        write_ranking(df, out_dir / f"{name}.tsv")
        timings.record(name, t_prep if i == 0 else 0.0, m["score_s"], m["sel_s"], dev, int(cand.sum()), f"link={l_meth}, G={m['G']}, tau={m['tau']:.4f}, K={m['K']}")
        out[name] = df
    return out


def run_cluster_genomic(
    bundle: TrainBundle,
    out_dir: Path,
    timings: TimingLogger,
    dev: torch.device,
    max_na: float = DEFAULT_MAX_NA,
    target_win: int = 2_000,
    max_win: int = 3_000,
    target_k: int = 50_000,
    n_workers: int = 8,
    name: str = "cluster_genomic",
) -> pd.DataFrame:
    reset_gpu_peak(dev)
    t0 = time.perf_counter()
    cand = bundle.candidate_mask(max_na=max_na)
    cand_idx = np.flatnonzero(cand).astype(np.int64)
    ch = bundle.cpg["chrom_idx"].to_numpy(np.int64)[cand_idx]
    groups = []
    for c in np.unique(ch):
        loc = np.flatnonzero(ch == c)
        groups.extend([loc] if len(loc) <= max_win else list(np.array_split(loc, max(2, int(math.ceil(len(loc) / target_win))))))
    t_prep = time.perf_counter() - t0
    df, m = _cluster_and_rank(bundle, cand, cand_idx, groups, "average", target_k, True, dev, n_workers)
    write_ranking(df, out_dir / f"{name}.tsv")
    timings.record(name, t_prep, m["score_s"], m["sel_s"], dev, int(cand.sum()), f"windows={m['G']}, tau={m['tau']:.4f}, K={m['K']}")
    return df
