"""svd_qr: CpGs that point in different directions of the low-rank space of the data.

Each candidate is a vector of SVD_RANK coordinates (its row of V). Pivoted QR selects the longest
vector, removes its direction from the others, and repeats. After at most SVD_RANK picks no
direction is left: the QR starts again on the CpGs not selected yet, until `depth` is reached.
"""
from __future__ import annotations

import numpy as np
import torch

from .common import TrainData


@torch.no_grad()
def pivoted_qr(A_init: torch.Tensor, n_pick: int, refresh: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Columns of A_init picked one at a time: the one with the largest norm, whose direction is then
    removed from all the others. Stops when no direction is left. Returns (columns, norms)."""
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


def rank_svd_qr(data: TrainData, depth: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The first `depth` CpGs are selected by the QR, the others follow by leverage (squared norm
    of their SVD coordinates, weighted by the singular values)."""
    s, v = data.svd
    depth = min(depth, len(v))
    left = np.arange(len(v))
    picks, score, done = [], [], 0
    while done < depth:
        vectors = torch.as_tensor(v[left].T, device=data.device)
        loc, norm = pivoted_qr(vectors, depth - done)
        if not len(loc):
            break
        picks.append(left[loc])
        score.append(norm + float(depth - done))       # decreasing from one QR to the next
        left, done = np.delete(left, loc), done + len(loc)

    leverage = ((v[left].astype(np.float64) * s) ** 2).sum(axis=1)
    by_leverage = np.argsort(-leverage, kind="mergesort")
    order = np.concatenate([*picks, left[by_leverage]])
    return data.candidates[order], np.concatenate([*score, leverage[by_leverage]])
