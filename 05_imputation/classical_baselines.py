#!/usr/bin/env python3
"""Classical baselines for CpG imputation on the EWAS blood split (train / val / test of
split.tsv), with the same visible and hidden CpGs as train.py and evaluate.py.

Two kinds of task:
    --input-set top50k (default)
        the input set is always visible and every other measured CpG is reconstructed,
        as train.py --input-set top50k ("from 50K to 450K").
    --scenarios epic 27k random10 random20 random40 random70
        the CpGs hidden by masks.scenario_hidden (the same as evaluate.py) are reconstructed
        from every other measured CpG (input set "all"): random10 = 10% of the 450K CpGs
        hidden at random ("from 450K to 450K"), epic = the 450K CpGs not on EPIC, 27k = the
        450K CpGs not on 27K. Hidden CpGs are whole CpGs, the same in every sample.

Everything is fitted on the train split. The hyperparameters (k, lambda, number of components)
are chosen on the val samples, on a set of tuning CpGs disjoint from the scored ones. Test is
scored only when asked (--splits val test), with the hyperparameters chosen on val.

Methods (in z-scores of the train mean / sd of each CpG, as in data.py):
    mean     train mean of the CpG, the same for every sample (the floor to beat)
    median   train median of the CpG (what pyaging does for a missing clock CpG)
    meta     metadata only: linear regression of each CpG on age, age^2, sex, smoking, disease,
             tissue (unknown = its own level), least squares over the measured train values
    knn      mean of the k nearest train samples (distance on the visible CpGs), over the
             neighbours that measure the CpG
    ridge    kernel ridge from the visible CpGs (linear kernel, as baselines.Ridge)
    pcr      linear regression on the first r principal components of the visible CpGs
             (same eigendecomposition as ridge)
knn, ridge and pcr only need the linear kernel between samples over the visible CpGs; it is
computed by blocks of CpGs, so even 450K visible CpGs fit in memory.

Missing values: a missing visible value -> train mean (z = 0); for ridge / pcr a missing train
target is set to the train mean; metrics only on measured values.

Metrics, per method x evaluation set: beta RMSE and MAE (predictions clipped to [0, 1]) on
--max-cpgs random target CpGs ("random") and on the target CpGs of config.CLOCKS ("clock").
"val64" = the first 64 val samples, the ones train.py validates on (its beta-rmse uses every
target CpG and no clipping, so it is close but not identical).

Writes only to --out-dir: baselines_<input set>[_<scenario>].csv and the same with _tuning.

Usage (compute node):
    python 05_imputation/classical_baselines.py --out-dir ~/epiclock_test/05_imputation \
        --max-train 1000 --max-cpgs 5000 --tune-cpgs 1000                       # quick test
    python 05_imputation/classical_baselines.py --out-dir ~/epiclock_test/05_imputation
    python 05_imputation/classical_baselines.py --out-dir ... --scenarios epic random10
    python 05_imputation/classical_baselines.py --out-dir ... --splits val test  # final numbers
    python 05_imputation/classical_baselines.py --out-dir ... \
        --input-set top50k tsv:<dir>/svd_qr.tsv:50000 ...                # several input sets
    python 05_imputation/classical_baselines.py --out-dir ... --common-targets \
        --input-set top50k tsv:<dir>/svd_qr.tsv:50000 ...                # same targets for all

Input sets select different CpGs, so they leave different CpGs to reconstruct: e.g. the most
variable CpGs as input leave the least variable (easiest) ones as targets. Compare input sets
with --common-targets: only CpGs outside every given input set are tuned and scored.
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
from masks import scenario_hidden  # noqa: E402

METHODS = ["mean", "median", "meta", "knn", "ridge", "pcr"]
KERNEL_METHODS = {"knn", "ridge", "pcr"}
KS = [1, 2, 3, 5, 10, 20, 50, 100]
LAMBDAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
COMPONENTS = [10, 30, 100, 300, 1000, 3000, 5000]
META_LAMBDA = 1.0      # small ridge penalty: keeps the per-CpG metadata fits solvable
CHUNK = 4096           # target CpGs per block in the metadata fit
GRAM_BLOCK = 8192      # visible CpGs per block in the kernel
N_VAL64 = 64           # train.py: N_VAL


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True,
                   help="folder for the CSVs (tests: ~/epiclock_test/05_imputation)")
    p.add_argument("--input-set", nargs="+", default=None,
                   help="one or more keys of config.INPUT_SETS or tsv:<ranking.tsv>:<k> "
                        "(default: top50k, or all with --scenarios)")
    p.add_argument("--common-targets", action="store_true",
                   help="tune and score only CpGs outside every given input set, so that all "
                        "input sets are scored on the same CpGs (output name ends in _common)")
    p.add_argument("--scenarios", nargs="+", default=[],
                   help="masks.scenario_hidden names: epic 27k random10 random20 random40 random70")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--with-meta", action="store_true",
                   help="give knn / ridge / pcr the metadata as well, like the transformer runs "
                        "(train.py, meta_drop): the metadata regression is fitted first and the "
                        "kernel methods impute its residual, then the two parts are added back. "
                        "mean and median are unaffected; do not combine it with --methods meta, "
                        "which would then be fitted on its own residual")
    p.add_argument("--components", nargs="+", type=int, default=None,
                   help="numbers of principal components to try for pcr "
                        f"(default: {COMPONENTS})")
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
def split_rows(data, max_train, splits):
    """Train rows (a fixed random subset with --max-train) and the rows of the scored splits."""
    tr = data.rows("train")
    if max_train and len(tr) > max_train:
        sub = np.random.default_rng([SEED, 2])
        tr = np.sort(sub.choice(tr, size=max_train, replace=False))
    evals = {"val": data.rows("val")}
    if "test" in splits:
        evals["test"] = data.rows("test")
    return tr, evals


def set_tag(in_name):
    """Short name of an input set for file names: tsv:<dir>/svd_qr.tsv:50000 -> svd_qr_50k."""
    if not in_name.startswith("tsv:"):
        return in_name
    path, k = in_name[4:].rsplit(":", 1)
    k = int(k)
    return f"{Path(path).stem}_{k // 1000}k" if k % 1000 == 0 else f"{Path(path).stem}_{k}"


def common_exclude(data, in_names):
    """CpGs in at least one of the input sets: excluded from the targets with --common-targets."""
    out = np.zeros(len(data.cpg), bool)
    for name in in_names:
        out |= input_set(data.cpg, name)
    return out


def select_cpgs(data, in_name, scen, tune_cpgs, max_cpgs, exclude=None):
    """Visible CpGs and target columns of one task (input set x scenario), the same in every
    script and with or without --max-train. Returns vis_idx, q_idx = tuning | random scored |
    clock target CpGs, the slices of the three parts in q_idx, and a line for the log.
    exclude (bool over the universe, optional): CpGs never tuned or scored on; with the union
    of several input sets every one of them gets the same tuning / scored / clock CpGs."""
    observed = data.cpg["n_obs"].to_numpy() > 0
    hidden = scenario_hidden(scen, data.cpg) if scen else np.zeros(len(data.cpg), bool)
    visible = input_set(data.cpg, in_name) & observed & ~hidden
    target = observed & ~visible
    if exclude is not None:
        target &= ~exclude
    if not target.any():
        raise SystemExit(f"{in_name} {scen or ''}: no CpG to reconstruct")
    rng = np.random.default_rng([SEED, 1])
    feats = clock_features(pd.Index(data.cpg["probe"]))
    clock_all = np.unique(np.concatenate([feats[c] for c in CLOCKS]))
    clock_idx = clock_all[target[clock_all]]
    pool = rng.permutation(np.setdiff1d(np.flatnonzero(target), clock_idx))
    tune_idx = np.sort(pool[:tune_cpgs])
    rest = pool[tune_cpgs:]
    score_idx = np.sort(rest if max_cpgs == 0 else rest[:max_cpgs])
    q_idx = np.concatenate([tune_idx, score_idx, clock_idx])
    nt, ns = len(tune_idx), len(score_idx)
    cols = {"tune": slice(0, nt), "random": slice(nt, nt + ns), "clock": slice(nt + ns, len(q_idx))}
    vis_idx = np.flatnonzero(visible)
    info = (f"visible {len(vis_idx)} CpGs | targets {int(target.sum())} "
            f"(tuning {nt}, scored {ns}, clock {len(clock_idx)} of {len(clock_all)})")
    return vis_idx, q_idx, cols, info


def z_block(data, rows, cols):
    """z-scores of the given rows x columns of data.X (float32, NaN = not measured)."""
    return to_z(data.X[np.ix_(rows, cols)], data.mean[cols], data.sdz[cols])


def gram(data, rows, cols):
    """Z Z^T over the given columns for the given rows (z-scores, missing = 0), by blocks of
    columns: the rows x columns matrix is never held in memory."""
    g = np.zeros((len(rows), len(rows)))
    for a in range(0, len(cols), GRAM_BLOCK):
        z = np.nan_to_num(z_block(data, rows, cols[a:a + GRAM_BLOCK]))
        g += z @ z.T
    return g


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


def score_rows(method, param, preds, truth, mean_q, sdz_q, cols, sec):
    """Result rows of one method: beta RMSE / MAE per scored split (+ val64) x CpG set.
    preds / truth: split -> samples x q_idx (z-scores / betas)."""
    out = []
    for s, pred in preds.items():
        sets = {s: slice(None)}
        if s == "val":
            sets["val64"] = slice(0, N_VAL64)
        for es, rows in sets.items():
            for cs in ["random", "clock"]:
                c = cols[cs]
                r, a, n = rmse_mae(pred[rows, c], truth[s][rows, c], mean_q[c], sdz_q[c])
                out.append({"method": method, "param": param, "eval_set": es, "cpgs": cs,
                            "n_samples": len(truth[s][rows]), "n_cpgs": c.stop - c.start,
                            "n_values": n, "rmse": r, "mae": a, "seconds": round(sec, 1)})
    return out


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


def nearest(d2, k):
    """Column indices of the k smallest values of each row of d2, nearest first."""
    k = min(k, d2.shape[1])
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(d2, idx, 1).argsort(1)
    return np.take_along_axis(idx, order, 1)


def pick(errs, method, name):
    """Value with the lowest tuning error; warns when it is the first or last value tried."""
    best = min(errs, key=errs.get)
    if len(errs) > 1 and best in (min(errs), max(errs)):
        print(f"  warning: {method} {name}={best} is at the edge of the grid", flush=True)
    return best


def knn_predict(order, k, y, m):
    """Mean of the k nearest train samples, over those that measure the CpG (0 if none)."""
    w = np.zeros((len(order), y.shape[0]), np.float32)
    np.put_along_axis(w, order[:, :k], 1.0, axis=1)
    num, den = w @ y, w @ m
    return np.where(den > 0, num / np.maximum(den, 1.0), 0.0).astype(np.float32)


class Spectral:
    """Eigendecomposition of the train linear kernel K = Z Z^T / n_visible.

    Kernel ridge and principal component regression differ only by a filter on the
    eigenvalues s: prediction = k(x) V diag(f(s)) V^T Y, with f = 1 / (s + lambda) for ridge
    and f = 1 / s on the r largest eigenvalues (0 elsewhere) for pcr."""

    def __init__(self, k_tr):
        s, v = np.linalg.eigh(k_tr)
        self.s, self.v = np.clip(s, 0.0, None), v.astype(np.float32)

    def project(self, k_x):
        """k(x) V for the rows of the cross kernel k_x (n x n_train)."""
        return k_x.astype(np.float32) @ self.v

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
# ONE TASK (input set x scenario)
# --------------------------------------------------------------------------
def run(data, args, in_name, scen, tr, evals, exclude=None):
    t_start = time.time()
    tag = set_tag(in_name) if scen is None else f"{set_tag(in_name)}_{scen}"
    if exclude is not None:
        tag += "_common"
    if args.with_meta:
        tag += "_meta"
    vis_idx, q_idx, cols, info = select_cpgs(data, in_name, scen, args.tune_cpgs, args.max_cpgs,
                                             exclude)
    print(f"\n=== {tag}: {info} | train {len(tr)} | "
          + " | ".join(f"{s} {len(r)}" for s, r in evals.items()), flush=True)

    # kernel between samples over the visible CpGs (train first, then the evaluated splits)
    n_tr = len(tr)
    if KERNEL_METHODS & set(args.methods):
        t0 = time.time()
        rows = np.concatenate([tr, *evals.values()])
        pos, a = {}, n_tr
        for s, r in evals.items():
            pos[s] = slice(a, a + len(r))
            a += len(r)
        g = gram(data, rows, vis_idx)
        sq = np.diag(g).copy()
        k_tr = g[:n_tr, :n_tr] / len(vis_idx)
        k_x = {s: g[pos[s], :n_tr] / len(vis_idx) for s in evals}
        d2 = {s: sq[pos[s]][:, None] + sq[:n_tr][None] - 2 * g[pos[s], :n_tr] for s in evals}
        del g
        print(f"  kernel over {len(vis_idx)} CpGs in {time.time() - t0:.0f}s", flush=True)

    # targets
    mean_q, sdz_q = data.mean[q_idx], data.sdz[q_idx]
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

    # --with-meta: fit the metadata first, then let the kernel methods impute its residual.
    # y_tr is residualised in place and block by block: a whole extra n_train x n_targets
    # float32 would be 16 GB at K = 50000, and the peak is already 86 GiB.
    meta_b = None
    if args.with_meta:
        if "meta" in args.methods:
            print("  WARNING: --with-meta with --methods meta: meta would be fitted on its own "
                  "residual and return about zero", flush=True)
        t0 = time.time()
        meta_b = fit_meta(f_tr, y_tr, m_tr)
        for c in range(0, y_tr.shape[1], CHUNK):
            sl = slice(c, c + CHUNK)
            y_tr[:, sl] -= (f_tr @ meta_b[:, sl]).astype(np.float32)
            y_tr[:, sl] *= m_tr[:, sl]                    # unmeasured stay exactly 0
        print(f"  metadata fitted on {f_tr.shape[1]} features, residual taken "
              f"in {time.time() - t0:.0f}s", flush=True)

    def meta_part(s, sl=slice(None)):
        """Metadata prediction of split s on the target columns sl (0 without --with-meta)."""
        if meta_b is None:
            return np.float32(0.0)
        return (f_x[s] @ meta_b[:, sl]).astype(np.float32)

    print(f"  data ready in {time.time() - t_start:.0f}s", flush=True)

    def tune_err(pred_tune):
        return rmse_mae(pred_tune, truth["val"][:, cols["tune"]],
                        mean_q[cols["tune"]], sdz_q[cols["tune"]])[0]

    mp_tune = meta_part("val", cols["tune"])        # 0.0 senza --with-meta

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
            order = {s: nearest(d2[s], max(KS)) for s in evals}
            errs = {}
            for k in KS:
                if k <= n_tr:
                    pt = knn_predict(order["val"], k, y_tr[:, cols["tune"]], m_tr[:, cols["tune"]])
                    errs[k] = tune_err(pt + mp_tune)
                    tuning.append({"method": method, "param": f"k={k}", "val_rmse_tune": errs[k]})
            k = pick(errs, method, "k")
            param = f"k={k}"
            preds = {s: knn_predict(order[s], k, y_tr, m_tr) + meta_part(s) for s in evals}
        else:                                                     # ridge, pcr
            if spec is None:
                spec = Spectral(k_tr)
                kv = {s: spec.project(k_x[s]) for s in evals}
                p_tune = spec.v.T @ y_tr[:, cols["tune"]]
            grid = LAMBDAS if method == "ridge" else (args.components or COMPONENTS)
            name = "lambda" if method == "ridge" else "r"
            errs = {}
            for g in grid:
                f = spec.filt(method, g)
                if f is None:
                    continue
                errs[g] = tune_err((kv["val"] * f) @ p_tune + mp_tune)
                tuning.append({"method": method, "param": f"{name}={g}", "val_rmse_tune": errs[g]})
            g = pick(errs, method, name)
            param = f"{name}={g}"
            f = spec.filt(method, g)
            preds = {s: ((((kv[s] * f) @ spec.v.T) @ y_tr) + meta_part(s)).astype(np.float32)
                     for s in evals}
        sec = time.time() - t0
        results += score_rows(method, param, preds, truth, mean_q, sdz_q, cols, sec)
        val_r = [x["rmse"] for x in results
                 if x["method"] == method and x["eval_set"] == "val" and x["cpgs"] == "random"][0]
        print(f"  {method:7s} {param:12s} val rmse {val_r:.4f}  ({sec:.0f}s)", flush=True)

    res = pd.DataFrame(results)
    res["with_meta"] = bool(args.with_meta)
    res.insert(0, "targets", "common" if exclude is not None else "own")
    res.insert(0, "scenario", scen or "none")
    res.insert(0, "input_set", set_tag(in_name))
    res.insert(3, "n_visible", len(vis_idx))
    out = args.out_dir / f"baselines_{tag}.csv"
    res.to_csv(out, index=False)
    tun = pd.DataFrame(tuning)
    tun.insert(0, "scenario", scen or "none")
    tun.insert(0, "input_set", set_tag(in_name))
    tun.to_csv(args.out_dir / f"baselines_{tag}_tuning.csv", index=False)
    print(f"\n{tag}: beta RMSE (random target CpGs / clock target CpGs):")
    print(res.pivot_table(index=["method", "param"], columns=["eval_set", "cpgs"], values="rmse",
                          sort=False).round(4).to_string())
    print(f"wrote {out} | {time.time() - t_start:.0f}s", flush=True)


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    in_names = args.input_set or ["all" if args.scenarios else "top50k"]
    for scen in args.scenarios:
        scenario_hidden(scen, pd.DataFrame({"on_epic": [True], "on_27k": [True]}))  # name check
    if args.common_targets and args.scenarios:
        raise SystemExit("--common-targets is for several input sets without --scenarios")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    data = load_ewas_data(args.data_dir, splits=sorted({"train", "val", *args.splits}))

    exclude = common_exclude(data, in_names) if args.common_targets else None
    if exclude is not None:
        print(f"common targets: CpGs outside all {len(in_names)} input sets "
              f"(union of the input sets {int(exclude.sum())} CpGs)", flush=True)
    tr, evals = split_rows(data, args.max_train, args.splits)
    for in_name in in_names:
        for scen in args.scenarios or [None]:
            run(data, args, in_name, scen, tr, evals, exclude)
    print(f"\ntotal {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
