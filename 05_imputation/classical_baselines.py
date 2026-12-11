#!/usr/bin/env python3
"""Classical baselines for "input set (+ metadata) -> every other CpG" on the EWAS blood split.

The task is the one train.py trains for an input subset (e.g. top50k): the input CpGs are
always visible and every other measured CpG has to be reconstructed. Everything is fitted on
the train split. The hyperparameters (k, lambda, number of components) are chosen on the val
samples, on a set of tuning CpGs disjoint from the scored ones. Test is scored only when asked
(--splits val test), with the hyperparameters chosen on val.

Methods (in z-scores of the train mean / sd of each CpG, as in data.py):
    mean     train mean of the CpG, the same for every sample (the floor to beat)
    median   train median of the CpG (what pyaging does for a missing clock CpG)
    meta     metadata only: linear regression of each CpG on age, age^2, sex, smoking, disease,
             tissue (unknown = its own level), least squares over the measured train values
    knn      mean of the k nearest train samples (distance on the input CpGs), over the
             neighbours that measure the CpG
    ridge    kernel ridge from the input CpGs (linear kernel, as baselines.Ridge)
    pcr      linear regression on the first r principal components of the input CpGs
             (same eigendecomposition as ridge)

Missing values: input NaN -> train mean (z = 0); for ridge / pcr a missing train target is set
to the train mean; metrics only on measured values.

Metrics, per method x evaluation set: beta RMSE and MAE (predictions clipped to [0, 1]) on
--max-cpgs random target CpGs ("random") and on the target CpGs of config.CLOCKS ("clock").
"val64" = the first 64 val samples, the ones train.py validates on (its beta-rmse uses every
target CpG and no clipping, so it is close but not identical).

Writes only to --out-dir: baselines_<input set>.csv and baselines_<input set>_tuning.csv.

Usage (compute node):
    python 05_imputation/classical_baselines.py --out-dir ~/epiclock_test/05_imputation \
        --max-train 1000 --max-cpgs 5000 --tune-cpgs 1000                       # quick test
    python 05_imputation/classical_baselines.py --out-dir ~/epiclock_test/05_imputation
    python 05_imputation/classical_baselines.py --out-dir ... --splits val test  # final numbers
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import AGE_SCALE, CLOCKS, EWAS_BLOOD, SEED  # noqa: E402
from data import CAT_FIELDS, from_z, input_set, load_ewas_data, to_z  # noqa: E402
from evaluate import clock_features  # noqa: E402

METHODS = ["mean", "median", "meta", "knn", "ridge", "pcr"]
KS = [1, 2, 3, 5, 10, 20, 50, 100]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
COMPONENTS = [10, 30, 100, 300, 1000, 3000, 5000]
META_LAMBDA = 1.0      # small ridge penalty: keeps the per-CpG metadata fits solvable
CHUNK = 4096           # target CpGs per block in the metadata fit
N_VAL64 = 64           # train.py: N_VAL


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True,
                   help="folder for the CSVs (tests: ~/epiclock_test/05_imputation)")
    p.add_argument("--input-set", default="top50k", help="key of config.INPUT_SETS")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                   help="splits to score (val is always used for tuning); test only at the end")
    p.add_argument("--max-cpgs", type=int, default=50_000, help="random target CpGs scored, 0 = all")
    p.add_argument("--tune-cpgs", type=int, default=5_000, help="target CpGs for choosing k / lambda / r")
    p.add_argument("--max-train", type=int, default=0, help="random train subset, 0 = all (quick tests)")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
def z_block(data, rows, cols):
    """z-scores of the given rows x columns of data.X (float32, NaN = not measured)."""
    return to_z(data.X[np.ix_(rows, cols)], data.mean[cols], data.sdz[cols])


def meta_features(data, rows, age_fill):
    """Design matrix of the metadata: age, age^2, age missing, one-hot of every categorical
    field (code 0 = unknown is a level of its own)."""
    s = data.samples.iloc[rows]
    age = s["age"].to_numpy(np.float64) / AGE_SCALE
    miss = np.isnan(age)
    age = np.where(miss, age_fill, age)
    cols = [age, age ** 2, miss.astype(np.float64)]
    for k in CAT_FIELDS:
        code = s[k].to_numpy()
        cols += [(code == c).astype(np.float64) for c in range(data.n_cat[k])]
    return np.stack(cols, axis=1)


def rmse_mae(pred_z, truth, mean, sdz):
    """Beta RMSE, MAE and number of values, over the measured truth values."""
    d = from_z(pred_z, mean, sdz) - truth
    d = d[~np.isnan(d)].astype(np.float64)
    if not len(d):
        return np.nan, np.nan, 0
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d))), len(d)


# --------------------------------------------------------------------------
# METHODS
# --------------------------------------------------------------------------
def fit_meta(f, y, m, lam=META_LAMBDA):
    """Per-CpG ridge regression on the metadata over the measured train values only.
    f: n x p design, y: n x q z-scores (0 where missing), m: n x q (1 = measured). -> p x q."""
    n, p = f.shape
    outer = (f[:, :, None] * f[:, None, :]).reshape(n, p * p)
    eye = lam * np.eye(p)
    b = np.empty((p, y.shape[1]))
    for c in range(0, y.shape[1], CHUNK):
        mc = m[:, c:c + CHUNK].astype(np.float64)
        g = (outer.T @ mc).T.reshape(-1, p, p) + eye             # chunk x p x p
        rhs = (f.T @ y[:, c:c + CHUNK].astype(np.float64)).T       # chunk x p
        b[:, c:c + CHUNK] = np.linalg.solve(g, rhs[..., None])[..., 0].T
    return b


def nearest(a, b, k):
    """Indices of the k nearest rows of b for each row of a (squared euclidean), nearest first."""
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * (a @ b.T)
    k = min(k, b.shape[0])
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d2, idx, 1).argsort(1)
    return np.take_along_axis(idx, order, 1)


def knn_predict(order, k, y, m):
    """Mean of the k nearest train samples, over those that measure the CpG (0 if none)."""
    w = np.zeros((len(order), y.shape[0]), np.float32)
    np.put_along_axis(w, order[:, :k], 1.0, axis=1)
    num, den = w @ y, w @ m
    return np.where(den > 0, num / np.maximum(den, 1.0), 0.0).astype(np.float32)


class Spectral:
    """Eigendecomposition of the train linear kernel K = Z Z^T / n_in (Z: input z-scores).

    Kernel ridge and principal component regression differ only by a filter on the
    eigenvalues s: prediction = k(x) V diag(f(s)) V^T Y, with f = 1 / (s + lambda) for ridge
    and f = 1 / s on the r largest eigenvalues (0 elsewhere) for pcr."""

    def __init__(self, z_tr):
        self.z_tr, self.scale = z_tr, 1.0 / z_tr.shape[1]
        k = (z_tr @ z_tr.T).astype(np.float64) * self.scale
        s, v = np.linalg.eigh(k)
        self.s, self.v = np.clip(s, 0.0, None), v.astype(np.float32)

    def project(self, z):
        """k(x) V for the rows of z (n x n_train)."""
        return ((z @ self.z_tr.T) * self.scale) @ self.v

    def filt(self, method, g):
        if method == "ridge":
            return (1.0 / (self.s + g)).astype(np.float32)
        r = int(g)
        if r > int((self.s > 1e-6 * self.s.max()).sum()):
            return None                                           # more components than rank
        f = np.zeros_like(self.s)
        top = np.argsort(self.s)[::-1][:r]
        f[top] = 1.0 / self.s[top]
        return f.astype(np.float32)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    data = load_ewas_data(args.data_dir, splits=sorted({"train", "val", *args.splits}))
    rng = np.random.default_rng([SEED, 1])          # CpG choice: same with or without --max-train

    tr = data.rows("train")
    if args.max_train and len(tr) > args.max_train:
        sub = np.random.default_rng([SEED, 2])
        tr = np.sort(sub.choice(tr, size=args.max_train, replace=False))
    evals = {"val": data.rows("val")}
    if "test" in args.splits:
        evals["test"] = data.rows("test")

    # columns: input CpGs, then target CpGs = tuning | random scored | clock
    in_mask = input_set(data.cpg, args.input_set)
    target = (data.cpg["n_obs"].to_numpy() > 0) & ~in_mask
    in_idx = np.flatnonzero(in_mask)
    feats = clock_features(pd.Index(data.cpg["probe"]))
    clock_all = np.unique(np.concatenate([feats[c] for c in CLOCKS]))
    clock_idx = clock_all[target[clock_all]]
    pool = rng.permutation(np.setdiff1d(np.flatnonzero(target), clock_idx))
    tune_idx = np.sort(pool[:args.tune_cpgs])
    rest = pool[args.tune_cpgs:]
    score_idx = np.sort(rest if args.max_cpgs == 0 else rest[:args.max_cpgs])
    q_idx = np.concatenate([tune_idx, score_idx, clock_idx])
    nt, ns = len(tune_idx), len(score_idx)
    cols = {"tune": slice(0, nt), "random": slice(nt, nt + ns), "clock": slice(nt + ns, len(q_idx))}
    print(f"input set {args.input_set}: {len(in_idx)} CpGs | targets {int(target.sum())} "
          f"(tuning {nt}, scored {ns}, clock {len(clock_idx)} of {len(clock_all)}) | "
          f"train {len(tr)} | " + " | ".join(f"{s} {len(r)}" for s, r in evals.items()), flush=True)

    # everything the methods need, then the full matrix is released
    mean_q, sdz_q = data.mean[q_idx], data.sdz[q_idx]
    zin_tr = np.nan_to_num(z_block(data, tr, in_idx))
    zin = {s: np.nan_to_num(z_block(data, r, in_idx)) for s, r in evals.items()}
    truth = {s: data.X[np.ix_(r, q_idx)].astype(np.float32) for s, r in evals.items()}
    z_tr = z_block(data, tr, q_idx)
    med = None
    if "median" in args.methods:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns -> 0
            med = np.nan_to_num(np.nanmedian(z_tr, axis=0)).astype(np.float32)
    m_tr = (~np.isnan(z_tr)).astype(np.float32)
    y_tr = np.nan_to_num(z_tr)
    del z_tr
    age_fill = float(np.nanmean(data.samples["age"].to_numpy(float)[tr])) / AGE_SCALE
    f_tr = meta_features(data, tr, age_fill)
    f_x = {s: meta_features(data, r, age_fill) for s, r in evals.items()}
    data.X = None
    print(f"data ready in {time.time() - t_start:.0f}s", flush=True)

    def tune_err(pred_tune):
        return rmse_mae(pred_tune, truth["val"][:, cols["tune"]],
                        mean_q[cols["tune"]], sdz_q[cols["tune"]])[0]

    results, tuning, spec = [], [], None
    for method in args.methods:
        t0 = time.time()
        param = ""
        if method == "mean":
            preds = {s: np.zeros((len(r), len(q_idx)), np.float32) for s, r in evals.items()}
        elif method == "median":
            preds = {s: np.tile(med, (len(r), 1)) for s, r in evals.items()}
        elif method == "meta":
            b = fit_meta(f_tr, y_tr, m_tr)
            preds = {s: (f_x[s] @ b).astype(np.float32) for s in evals}
        elif method == "knn":
            order = {s: nearest(zin[s], zin_tr, max(KS)) for s in evals}
            errs = {}
            for k in KS:
                if k <= len(tr):
                    pt = knn_predict(order["val"], k, y_tr[:, cols["tune"]], m_tr[:, cols["tune"]])
                    errs[k] = tune_err(pt)
                    tuning.append({"method": method, "param": f"k={k}", "val_rmse_tune": errs[k]})
            k = min(errs, key=errs.get)
            param = f"k={k}"
            preds = {s: knn_predict(order[s], k, y_tr, m_tr) for s in evals}
        else:                                                     # ridge, pcr
            if spec is None:
                print("  eigendecomposition of the train kernel ...", flush=True)
                spec = Spectral(zin_tr)
                kv = {s: spec.project(zin[s]) for s in evals}
                p_tune = spec.v.T @ y_tr[:, cols["tune"]]
            grid = LAMBDAS if method == "ridge" else COMPONENTS
            name = "lambda" if method == "ridge" else "r"
            errs = {}
            for g in grid:
                f = spec.filt(method, g)
                if f is None:
                    continue
                errs[g] = tune_err((kv["val"] * f) @ p_tune)
                tuning.append({"method": method, "param": f"{name}={g}", "val_rmse_tune": errs[g]})
            g = min(errs, key=errs.get)
            param = f"{name}={g}"
            f = spec.filt(method, g)
            preds = {s: (((kv[s] * f) @ spec.v.T) @ y_tr).astype(np.float32) for s in evals}
        sec = time.time() - t0

        for s, pred in preds.items():
            sets = {s: slice(None)}
            if s == "val":
                sets["val64"] = slice(0, N_VAL64)
            for es, rows in sets.items():
                for cs in ["random", "clock"]:
                    c = cols[cs]
                    r, a, n = rmse_mae(pred[rows, c], truth[s][rows, c], mean_q[c], sdz_q[c])
                    results.append({"method": method, "param": param, "eval_set": es, "cpgs": cs,
                                    "n_samples": len(truth[s][rows]), "n_cpgs": c.stop - c.start,
                                    "n_values": n, "rmse": r, "mae": a, "seconds": round(sec, 1)})
        val_r = [x["rmse"] for x in results
                 if x["method"] == method and x["eval_set"] == "val" and x["cpgs"] == "random"][0]
        print(f"  {method:7s} {param:12s} val rmse {val_r:.4f}  ({sec:.0f}s)", flush=True)

    res = pd.DataFrame(results)
    res.insert(0, "input_set", args.input_set)
    out = args.out_dir / f"baselines_{args.input_set}.csv"
    res.to_csv(out, index=False)
    pd.DataFrame(tuning).to_csv(args.out_dir / f"baselines_{args.input_set}_tuning.csv", index=False)
    print("\nbeta RMSE (random target CpGs / clock target CpGs):")
    print(res.pivot_table(index=["method", "param"], columns=["eval_set", "cpgs"], values="rmse",
                          sort=False).round(4).to_string())
    print(f"\nwrote {out} | total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
