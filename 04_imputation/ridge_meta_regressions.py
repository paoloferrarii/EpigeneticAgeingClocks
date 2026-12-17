#!/usr/bin/env python3
"""The two regressions of the report, fitted on the train split and evaluated in the same run:
their matrices are too large to be saved. The metrics and the output files are those of
evaluate.py, on the same targets as the trained models.

    meta    metadata only: a linear regression of each target CpG on age, age^2, sex, smoking,
            disease and tissue (unknown = a level of its own)
    ridge   meta + kernel ridge (linear kernel) from the panel CpGs to the residual of meta

Both work on the z-scores of dataset.py. A panel value or a train target that is not measured
counts as 0 (for ridge the residual is 0). Given lambda, the weights of ridge have a closed form;
lambda itself is the value of LAMBDAS with the lowest beta RMSE on the validation split, over all
the targets. The eigendecomposition of the kernel is computed once for every lambda.

Written in --out-dir (default results/imputation/): meta_<ranking>_<k>.csv,
ridge_<ranking>_<k>.csv and their _clock_ages.csv.

Usage (CPU node, about 90 GB of RAM at k = 50000):
    python 04_imputation/ridge_meta_regressions.py --ranking <dir>/svd_qr.tsv --k 50000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import AGE_SCALE, EWAS_BLOOD, RESULTS_DIR  # noqa: E402
from dataset import CAT_FIELDS, MethylationData, MethylationDataset, load_panel  # noqa: E402
from evaluate import evaluate, reconstruction_error, write_results  # noqa: E402

META_LAMBDA = 1.0      # small penalty: keeps the regression of each CpG solvable
LAMBDAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
BLOCK = 4096           # CpGs per block: keeps the temporary matrices small


# --------------------------------------------------------------------------
# META
# --------------------------------------------------------------------------
def meta_features(data: MethylationData, rows: np.ndarray, age_fill: float) -> np.ndarray:
    """Design matrix of the metadata: age, age^2, age missing, one-hot of every categorical
    field (code 0 = unknown is a level of its own). age_fill replaces an unknown age."""
    s = data.samples.iloc[rows]
    age = s["age"].to_numpy(np.float64) / AGE_SCALE
    missing = np.isnan(age)
    age = np.where(missing, age_fill, age)
    cols = [age, age ** 2, missing.astype(np.float64)]
    for field in CAT_FIELDS:
        code = s[field].to_numpy()
        cols += [(code == c).astype(np.float64) for c in range(data.n_cat[field])]
    return np.stack(cols, axis=1)


def fit_meta(f: np.ndarray, y: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Coefficients (features x targets) of one regression per target CpG, each on the train
    samples where that CpG is measured. f: samples x features; y: samples x targets (0 where
    not measured)."""
    n, p = f.shape
    outer = (f[:, :, None] * f[:, None, :]).reshape(n, p * p)
    coef = np.empty((p, y.shape[1]))
    for a in range(0, y.shape[1], BLOCK):
        sl = slice(a, a + BLOCK)
        gram = (outer.T @ measured[:, sl].astype(np.float64)).T.reshape(-1, p, p)
        rhs = (f.T @ y[:, sl].astype(np.float64)).T
        coef[:, sl] = np.linalg.solve(gram + META_LAMBDA * np.eye(p), rhs[..., None])[..., 0].T
    return coef


def subtract_meta(y: np.ndarray, measured: np.ndarray, f: np.ndarray, coef: np.ndarray) -> None:
    """Replaces y with the residual of meta, in place (a copy would take 16 GB at k = 50000)."""
    for a in range(0, y.shape[1], BLOCK):
        sl = slice(a, a + BLOCK)
        y[:, sl] -= (f @ coef[:, sl]).astype(np.float32)
        y[:, sl] *= measured[:, sl]


# --------------------------------------------------------------------------
# RIDGE
# --------------------------------------------------------------------------
def linear_kernel(data: MethylationData, rows: np.ndarray, panel_idx: np.ndarray) -> np.ndarray:
    """Z Z^T / K between the given samples over the K panel CpGs."""
    g = np.zeros((len(rows), len(rows)))
    for a in range(0, len(panel_idx), BLOCK):
        z = np.nan_to_num(data.z_block(rows, panel_idx[a:a + BLOCK]))
        g += z @ z.T
    return g / len(panel_idx)


class KernelRidge:
    """Ridge regression through the eigendecomposition K = V diag(s) V^T of the train kernel:
    prediction(x) = k(x) V diag(1 / (s + lambda)) V^T Y. Changing lambda only changes the
    diagonal, so no new fit is needed."""

    def __init__(self, k_train: np.ndarray, y: np.ndarray):
        """k_train: train x train kernel; y: train x targets."""
        s, v = np.linalg.eigh(k_train)
        self.s, self.v, self.y = np.clip(s, 0.0, None), v.astype(np.float32), y

    def predict(self, k_x: np.ndarray, lam: float) -> np.ndarray:
        """k_x: kernel between the new samples and the train ones."""
        scale = (1.0 / (self.s + lam)).astype(np.float32)
        return (((k_x.astype(np.float32) @ self.v) * scale) @ self.v.T) @ self.y


def choose_lambda(ridge: KernelRidge, k_val: np.ndarray, meta_val: np.ndarray,
                  val: MethylationDataset) -> float:
    """The value of LAMBDAS with the lowest beta RMSE on the validation split."""
    errors = {}
    for lam in LAMBDAS:
        pred_z = ridge.predict(k_val, lam)
        pred_z += meta_val
        errors[lam] = reconstruction_error(pred_z, val)["beta_rmse"]
        print(f"  lambda {lam:g}: val beta RMSE {errors[lam]:.5f}", flush=True)
    best = min(errors, key=errors.get)
    if best in (LAMBDAS[0], LAMBDAS[-1]):
        print(f"  warning: lambda {best:g} is at the edge of the grid", flush=True)
    return best


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ranking", type=Path, required=True,
                   help="ranking TSV (cpg_id, score, rank): its first --k CpGs are the panel")
    p.add_argument("--k", type=int, default=50_000, help="panel size")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--split", default="test", choices=["val", "test"], help="split to evaluate")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


def main():
    args = parse_args()
    data = MethylationData.load(args.data_dir, splits=sorted({"train", "val", args.split}))
    panel = load_panel(data.cpg, args.ranking, args.k)
    train, val, ev = (MethylationDataset(data, s, panel) for s in ("train", "val", args.split))
    print(f"panel {len(train.panel_idx)} CpGs | targets {len(train.target_idx)} | "
          f"train {len(train)} val {len(val)} {args.split} {len(ev)}", flush=True)
    tag = f"{args.ranking.stem}_{args.k}"
    info = {"ranking": args.ranking.stem, "k": args.k, "split": args.split}

    y = data.z_block(train.rows, train.target_idx)
    measured = ~np.isnan(y)
    np.nan_to_num(y, copy=False)

    age_fill = float(np.nanmean(data.samples["age"].to_numpy(float)[train.rows])) / AGE_SCALE
    f_train, f_val, f_ev = (meta_features(data, d.rows, age_fill) for d in (train, val, ev))
    coef = fit_meta(f_train, y, measured)
    meta_val, meta_ev = ((f @ coef).astype(np.float32) for f in (f_val, f_ev))
    write_results(args.out_dir, f"meta_{tag}", {"method": "meta", **info},
                  *evaluate(meta_ev, data, ev))

    subtract_meta(y, measured, f_train, coef)
    del measured
    rows = np.concatenate([train.rows, val.rows, ev.rows])
    n, n_val = len(train), len(val)
    k_all = linear_kernel(data, rows, train.panel_idx)[:, :n]      # every sample x train
    ridge = KernelRidge(k_all[:n], y)
    lam = choose_lambda(ridge, k_all[n:n + n_val], meta_val, val)
    pred_z = ridge.predict(k_all[n + n_val:], lam)
    pred_z += meta_ev
    write_results(args.out_dir, f"ridge_{tag}", {"method": "ridge", **info, "lambda": lam},
                  *evaluate(pred_z, data, ev))


if __name__ == "__main__":
    main()
