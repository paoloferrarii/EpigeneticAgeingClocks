"""cluster_hybrid_complete: one representative for each group of correlated CpGs.

1. K-means on the first EMBED_DIM SVD coordinates splits the candidates into about N_MACRO large
   clusters: hierarchical clustering needs all the pairwise correlations, impossible on 324k CpGs.
2. Inside each, hierarchical clustering with complete linkage and distance 1 - |r|. All the trees
   are cut at the same height, the one that gives `depth` clusters in total.
3. Each cluster is represented by the CpG that best explains the variance of its members. The
   representatives are ranked by the variance they explain.
Every CpG of a panel up to `depth` is therefore the representative of a cluster.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .common import TrainData

EMBED_DIM = 256
N_MACRO = 400
MAX_MACRO = 4_000       # larger macro-clusters are split again
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))


# --------------------------------------------------------------------------
# MACRO-CLUSTERS
# --------------------------------------------------------------------------
@torch.no_grad()
def signed_kmeans(U: torch.Tensor, k: int, iters: int = 25, seed: int = 0, chunk: int = 65_536) -> np.ndarray:
    """K-means on the unit rows of U that maximises |u . centre|: a row and its opposite are in the
    same cluster, like two CpGs with correlation r and -r. Returns the cluster of each row."""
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


def macro_clusters(data: TrainData, seed: int) -> list[np.ndarray]:
    """Groups of at most MAX_MACRO candidates (positions in data.candidates)."""
    s, v = data.svd
    w = v[:, :EMBED_DIM] * s[:EMBED_DIM]
    u = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    sign = np.sign(u[np.arange(len(u)), np.argmax(np.abs(u), axis=1)])
    sign[sign == 0] = 1.0
    U = torch.as_tensor((u * sign[:, None]).astype(np.float32), device=data.device)

    top = signed_kmeans(U, min(N_MACRO, max(1, len(U) // 50)), seed=seed)
    queue = [np.flatnonzero(top == c) for c in np.unique(top)]
    groups, split_seed = [], seed + 10_000
    while queue:
        m = queue.pop()
        if len(m) <= MAX_MACRO:
            groups.append(m)
            continue
        k = math.ceil(len(m) / (0.65 * MAX_MACRO))
        sub = signed_kmeans(U[torch.as_tensor(m, device=data.device)], k, iters=20, seed=split_seed)
        split_seed += 1
        labels = np.unique(sub)
        queue.extend(np.array_split(m, k) if len(labels) == 1 else [m[sub == c] for c in labels])
    return groups


# --------------------------------------------------------------------------
# HIERARCHICAL CLUSTERING
# --------------------------------------------------------------------------
def build_tree(r: np.ndarray) -> np.ndarray:
    """Complete-linkage tree of a group from its correlations r (scipy format, no rows for a
    single CpG)."""
    if len(r) == 1:
        return np.empty((0, 4))
    d = np.clip(1.0 - np.abs(r), 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(d, 0.0)
    return linkage(squareform(0.5 * (d + d.T), checks=False), method="complete")


def cut_height(trees: list[np.ndarray], n_clusters: int) -> float:
    """Largest height (up to the precision of the bisection) at which the trees have at least
    n_clusters clusters in total. Each merge above the cut is one more cluster."""
    merges = np.sort(np.concatenate([t[:, 2] for t in trees]))

    def count(height):
        return len(trees) + len(merges) - int(np.searchsorted(merges, height, side="right"))

    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if count(mid) >= n_clusters:
            lo = mid
        else:
            hi = mid
    return lo


def rank_cluster_hybrid(data: TrainData, depth: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The representatives of at least `depth` clusters, then the other members of the clusters by
    the variance that their representative leaves unexplained."""
    groups = [data.candidates[g] for g in macro_clusters(data, seed)]
    corr = []
    for cols in groups:
        z = data.unit_columns(cols)
        r = (z.T @ z).clamp(-1.0, 1.0)
        corr.append(r.fill_diagonal_(1.0).cpu().numpy())
    with ThreadPoolExecutor(WORKERS) as pool:
        trees = list(pool.map(build_tree, corr))
    height = cut_height(trees, min(depth, len(data.candidates)))

    measured, var = 1.0 - data.na_frac, data.sd.astype(np.float64) ** 2
    reps, rep_score, rest, rest_score = [], [], [], []
    for cols, r, tree in zip(groups, corr, trees):
        labels = fcluster(tree, t=height, criterion="distance") if len(cols) > 1 else np.ones(1)
        r2 = r.astype(np.float64) ** 2
        for c in np.unique(labels):
            m = np.flatnonzero(labels == c)
            explained = r2[np.ix_(m, m)] @ var[cols[m]]       # variance of the cluster, by member
            best = int(np.argmax(measured[cols[m]] * explained))
            reps.append(cols[m[best]])
            rep_score.append(explained[best])
            others = np.delete(m, best)
            rest.extend(cols[others])
            rest_score.extend(measured[cols[others]] * var[cols[others]] * (1.0 - r2[m[best], others]))
    print(f"  {len(groups)} macro-clusters, {len(reps)} clusters (cut at {height:.4f})", flush=True)

    reps, rep_score = np.array(reps, np.int64), np.array(rep_score)
    rest, rest_score = np.array(rest, np.int64), np.array(rest_score)
    i, j = np.argsort(-rep_score, kind="mergesort"), np.argsort(-rest_score, kind="mergesort")
    return np.concatenate([reps[i], rest[j]]), np.concatenate([rep_score[i], rest_score[j]])
