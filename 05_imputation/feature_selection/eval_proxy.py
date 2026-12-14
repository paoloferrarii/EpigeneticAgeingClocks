"""Phase A — Fast Validation Kernel Ridge Proxy & Top-K Structural Diagnostics.

Evaluates every ranking TSV on the validation split ONLY (never touches test):
  - Linear-kernel dual ridge reconstruction across K in {5K, 10K, 25K, 50K, 100K}.
  - Overall non-input validation beta-RMSE and z-MSE, plus clock-CpG RMSE
    (horvath2013, hannum, dnamphenoage).
  - Structural diagnostics at K = diag_k (default 50,000): Jaccard overlap matrix,
    na_frac_train & sd summaries, chromosome/EPIC/27K coverage, and within-set
    nearest-neighbor redundancy max_{k != j} |r_jk| on a 5,000-probe sample.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import CLOCK_FEATURES, CLOCKS  # noqa: E402
from data import SD_FLOOR  # noqa: E402

from .common import (
    TrainBundle,
    load_ewas_split_matrix,
    reset_gpu_peak,
)

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
DEFAULT_KS = (5_000, 10_000, 25_000, 50_000, 100_000)


def _load_clock_indices(cpg: pd.DataFrame) -> dict[str, np.ndarray]:
    if not CLOCK_FEATURES.exists():
        return {}
    feat = pd.read_csv(CLOCK_FEATURES)
    universe = pd.Index(cpg["probe"])
    out = {}
    for c in CLOCKS:
        idx = universe.get_indexer(feat.loc[feat["clock"] == c, "feature"].astype(str))
        out[c] = np.sort(idx[idx >= 0]).astype(np.int64)
    return out


def _ranking_to_indices(tsv_path: Path, probe_to_idx: dict[str, int]) -> np.ndarray:
    df = pd.read_csv(tsv_path, sep="\t", usecols=["cpg_id", "rank"]).sort_values("rank")
    return np.fromiter((probe_to_idx[p] for p in df["cpg_id"]), dtype=np.int64, count=len(df))


@torch.no_grad()
def _linear_kernels(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    cols: np.ndarray,
    mean: np.ndarray,
    sdz: np.ndarray,
    dev: torch.device,
    chunk: int = 16_384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute K_tr = Z_tr[:, S] Z_tr[:, S].T / |S| and K_va = Z_va[:, S] Z_tr[:, S].T / |S|."""
    n_tr, n_va = X_tr.shape[0], X_va.shape[0]
    K_tr = torch.zeros((n_tr, n_tr), dtype=torch.float32, device=dev)
    K_va = torch.zeros((n_va, n_tr), dtype=torch.float32, device=dev)
    for a in range(0, len(cols), chunk):
        cc = cols[a:a + chunk]
        mu = torch.as_tensor(mean[cc], dtype=torch.float32, device=dev)
        sd = torch.as_tensor(sdz[cc], dtype=torch.float32, device=dev)
        z_tr = torch.nan_to_num((torch.as_tensor(X_tr[:, cc], dtype=torch.float32, device=dev) - mu) / sd)
        z_va = torch.nan_to_num((torch.as_tensor(X_va[:, cc], dtype=torch.float32, device=dev) - mu) / sd)
        K_tr.addmm_(z_tr, z_tr.T)
        K_va.addmm_(z_va, z_tr.T)
    scale = 1.0 / float(max(len(cols), 1))
    K_tr.mul_(scale)
    K_va.mul_(scale)
    return K_tr, K_va


@torch.no_grad()
def _score_subset_ridge(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    sel_cols: np.ndarray,
    obs_mask: np.ndarray,
    mean: np.ndarray,
    sdz: np.ndarray,
    clocks: dict[str, np.ndarray],
    dev: torch.device,
    n_lambda_cpgs: int = 5_000,
    target_chunk: int = 20_000,
    seed: int = 0,
) -> dict:
    """Fit dual kernel ridge on train, tune lambda on val subset, score all held-out + clock CpGs."""
    n_cpg = X_tr.shape[1]
    in_mask = np.zeros(n_cpg, dtype=bool)
    in_mask[sel_cols] = True
    held_idx = np.flatnonzero(~in_mask & obs_mask)

    K_tr, K_va = _linear_kernels(X_tr, X_va, sel_cols, mean, sdz, dev)
    evals, evecs = torch.linalg.eigh(0.5 * (K_tr + K_tr.T))
    evals = evals.clamp(min=0.0)
    K_va_e = K_va @ evecs  # (N_va, N_tr)
    del K_tr, K_va

    # Tune ridge lambda on a fixed random subset of held-out CpGs
    rng = np.random.default_rng(seed)
    lam_cols = np.sort(rng.choice(held_idx, size=min(n_lambda_cpgs, len(held_idx)), replace=False))
    mu_l = torch.as_tensor(mean[lam_cols], dtype=torch.float32, device=dev)
    sd_l = torch.as_tensor(sdz[lam_cols], dtype=torch.float32, device=dev)
    Y_tr_l = torch.nan_to_num((torch.as_tensor(X_tr[:, lam_cols], dtype=torch.float32, device=dev) - mu_l) / sd_l)
    Y_va_l = (torch.as_tensor(X_va[:, lam_cols], dtype=torch.float32, device=dev) - mu_l) / sd_l
    ok_l = ~torch.isnan(Y_va_l)
    proj_l = evecs.T @ Y_tr_l

    best_lam, best_mse = LAMBDAS[0], float("inf")
    for lam in LAMBDAS:
        pred = K_va_e @ (proj_l / (evals + lam)[:, None])
        mse = float(((pred - torch.nan_to_num(Y_va_l)).square() * ok_l.float()).sum() / ok_l.sum().clamp(min=1))
        if mse < best_mse:
            best_mse, best_lam = mse, lam

    W = (K_va_e / (evals + best_lam)[None, :]) @ evecs.T  # (N_va, N_tr)
    del evals, evecs, K_va_e, Y_tr_l, Y_va_l, proj_l

    def eval_targets(cols: np.ndarray) -> tuple[float, float]:
        if len(cols) == 0:
            return float("nan"), float("nan")
        se_z, se_b, n_tot = 0.0, 0.0, 0.0
        for a in range(0, len(cols), target_chunk):
            cc = cols[a:a + target_chunk]
            mu = torch.as_tensor(mean[cc], dtype=torch.float32, device=dev)
            sd = torch.as_tensor(sdz[cc], dtype=torch.float32, device=dev)
            y_tr = torch.nan_to_num((torch.as_tensor(X_tr[:, cc], dtype=torch.float32, device=dev) - mu) / sd)
            x_va = torch.as_tensor(X_va[:, cc], dtype=torch.float32, device=dev)
            ok = ~torch.isnan(x_va)
            if not bool(ok.any()):
                continue
            pred_z = W @ y_tr
            true_z = torch.where(ok, (x_va - mu) / sd, 0.0)
            pred_b = (pred_z * sd + mu).clamp(0.0, 1.0)
            true_b = torch.where(ok, x_va, 0.0)
            m = ok.float()
            se_z += float(((pred_z - true_z).square() * m).sum())
            se_b += float(((pred_b - true_b).square() * m).sum())
            n_tot += float(m.sum())
        return (se_z / n_tot, math.sqrt(se_b / n_tot)) if n_tot > 0 else (float("nan"), float("nan"))

    z_mse, b_rmse = eval_targets(held_idx)
    row = {"k": int(len(sel_cols)), "best_lambda": best_lam, "val_z_mse": z_mse, "val_beta_rmse": b_rmse}

    all_clk = np.unique(np.concatenate(list(clocks.values()))) if clocks else np.empty(0, np.int64)
    if len(all_clk):
        clk_held = all_clk[~in_mask[all_clk]]
        _, row["clock_all_beta_rmse"] = eval_targets(clk_held)
        row["clock_n_in_set"] = int(in_mask[all_clk].sum())
        for cname, cidx in clocks.items():
            _, row[f"{cname}_beta_rmse"] = eval_targets(cidx[~in_mask[cidx]])

    del W
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return row


@torch.no_grad()
def _within_set_redundancy(bundle: TrainBundle, cols: np.ndarray, dev: torch.device, sample_n: int = 5_000, seed: int = 0) -> dict:
    """Distribution of max_{k in S, k != j} |r_jk| on a random sample of S."""
    rng = np.random.default_rng(seed)
    m = min(sample_n, len(cols))
    if m < 2:
        return {"nn_abs_r_mean": float("nan"), "nn_abs_r_median": float("nan"), "nn_abs_r_p90": float("nan")}
    sub_pos = np.sort(rng.choice(len(cols), size=m, replace=False))
    Z_sub = bundle.standardized_chunk(cols[sub_pos], dev, unit_norm=True)  # (N, m)
    max_r = torch.zeros(m, dtype=torch.float32, device=dev)
    sub_t = torch.as_tensor(cols[sub_pos], dtype=torch.int64, device=dev)
    for a in range(0, len(cols), 16_384):
        cc = cols[a:a + 16_384]
        Z_blk = bundle.standardized_chunk(cc, dev, unit_norm=True)
        R = (Z_sub.T @ Z_blk).abs()
        R.masked_fill_(sub_t[:, None] == torch.as_tensor(cc, dtype=torch.int64, device=dev)[None, :], -1.0)
        max_r = torch.maximum(max_r, R.max(dim=1).values)
    arr = max_r.clamp(0.0, 1.0).cpu().numpy()
    del Z_sub, max_r
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "nn_abs_r_mean": float(np.mean(arr)),
        "nn_abs_r_median": float(np.median(arr)),
        "nn_abs_r_p90": float(np.percentile(arr, 90)),
    }


def run_proxy_eval(
    bundle: TrainBundle,
    out_dir: Path,
    dev: torch.device,
    ks: tuple[int, ...] = DEFAULT_KS,
    diag_k: int = 50_000,
    seed: int = 0,
    ranking_files: list[Path] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all ranking TSVs in out_dir on validation split and write summary CSVs."""
    t0 = time.perf_counter()
    reset_gpu_peak(dev)
    if ranking_files is None:
        ranking_files = sorted(
            p for p in out_dir.glob("*.tsv") if p.name != "timings.tsv"
        )
    if not ranking_files:
        raise FileNotFoundError(f"no ranking TSV files found in {out_dir}")

    X_va, _ = load_ewas_split_matrix("val", bundle.data_dir)
    mean = bundle.mean
    sdz = np.maximum(bundle.sd, SD_FLOOR)
    obs = bundle.observed_mask
    clocks = _load_clock_indices(bundle.cpg)
    probe_to_idx = {p: i for i, p in enumerate(bundle.cpg["probe"].to_numpy())}
    eff_ks = [k for k in ks if k < bundle.n_cpg] or [min(ks[0], bundle.n_cpg - 1)]
    eff_diag_k = min(diag_k, bundle.n_cpg)

    eval_rows, diag_rows, top_sets = [], [], {}
    for p in ranking_files:
        name = p.stem
        order = _ranking_to_indices(p, probe_to_idx)
        for k in eff_ks:
            res = _score_subset_ridge(bundle.X_train, X_va, order[:k], obs, mean, sdz, clocks, dev, seed=seed)
            res["method"] = name
            eval_rows.append(res)
            print(f"[proxy] {name:22s} K={k:6d} | val beta-RMSE={res['val_beta_rmse']:.5f} z-MSE={res['val_z_mse']:.5f} (lam={res['best_lambda']})", flush=True)

        sel = order[:eff_diag_k]
        top_sets[name] = set(sel.tolist())
        red = _within_set_redundancy(bundle, sel, dev, seed=seed)
        cpg_s = bundle.cpg.iloc[sel]
        diag_rows.append({
            "method": name,
            "k": eff_diag_k,
            "na_mean": float(cpg_s["na_frac_train"].mean()),
            "na_median": float(cpg_s["na_frac_train"].median()),
            "sd_mean": float(cpg_s["sd"].mean()),
            "sd_median": float(cpg_s["sd"].median()),
            "n_chroms": int(cpg_s["chrom_idx"].nunique()),
            "on_epic_frac": float(cpg_s["on_epic"].mean()),
            "on_27k_frac": float(cpg_s["on_27k"].mean()),
            **red,
        })

    names = list(top_sets)
    jacc = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            inter = len(top_sets[a] & top_sets[b])
            union = len(top_sets[a] | top_sets[b])
            jacc.loc[a, b] = inter / float(max(union, 1))

    eval_df = pd.DataFrame(eval_rows)
    cols_first = ["method", "k", "val_beta_rmse", "val_z_mse", "best_lambda"]
    eval_df = eval_df[cols_first + [c for c in eval_df.columns if c not in cols_first]]
    diag_df = pd.DataFrame(diag_rows)

    eval_df.to_csv(out_dir / "proxy_eval_val.csv", index=False)
    diag_df.to_csv(out_dir / f"diagnostics_top{eff_diag_k // 1000}k.csv", index=False)
    jacc.to_csv(out_dir / f"jaccard_top{eff_diag_k // 1000}k.csv")
    print(f"[proxy] completed {len(ranking_files)} methods in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    return eval_df, diag_df, jacc
