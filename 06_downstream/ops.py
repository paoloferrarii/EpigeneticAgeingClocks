#!/usr/bin/env python3
"""Downstream ridge ops: ages | disease | diag.

Same CSV outputs as before. Shared data root via paths.py / EPICLOCK_DATA.

Notebooks (downstream_applications, ridge_weight_ablation) should read the
existing CSVs under EPICLOCK_DATA / results/eval — run this module only to
regenerate those caches after a panel/data change.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.linalg import lstsq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "06_downstream"), str(ROOT / "05_imputation")]

from paths import (  # noqa: E402
    CLOCK_AGES,
    DATA,
    DEFAULT_PANEL,
    EVAL,
    GSE_DISEASE,
    RIDGE_DIAG,
)

os.environ.setdefault("EPICLOCK_DATA", str(DATA))

from kernel_ridge import CHUNK, LAMBDAS, N_LAMBDA_CPGS, Ridge  # noqa: E402
from config import CLOCKS  # noqa: E402
from data import from_z, input_set, load_ewas_data  # noqa: E402
from evaluate import clock_ages, clock_features, corr, mae, rmse  # noqa: E402


class LeanRidge(Ridge):
    """Same fit as baselines.Ridge, but keep eigendecomp instead of full P."""

    @torch.no_grad()
    def fit(self, hidden):
        vis = self.visible(hidden)
        key = vis.tobytes()
        if key in self._cache:
            return self._cache[key]

        k_tr = torch.as_tensor(
            self.kernel(self.tr_x, self.tr_idx, self.tr_x, self.tr_idx, vis),
            dtype=torch.float64, device=self.dev,
        )
        evals, evecs = torch.linalg.eigh(0.5 * (k_tr + k_tr.T))
        evals = evals.clamp(min=0.0)
        del k_tr

        cand = np.flatnonzero(~vis & self.observed)
        cols = np.random.default_rng(0).choice(
            cand, size=min(N_LAMBDA_CPGS, len(cand)), replace=False
        )
        k_va = torch.as_tensor(
            self.kernel(self.va_x, self.va_idx, self.tr_x, self.tr_idx, vis),
            dtype=torch.float64, device=self.dev,
        )
        y_tr = self._z_tensor(self.tr_x, self.tr_idx, cols, zero_na=True).double()
        y_va = self._z_tensor(self.va_x, self.va_idx, cols, zero_na=False).double()
        ok = ~torch.isnan(y_va)
        proj = evecs.T @ y_tr
        k_va_e = k_va @ evecs

        errs = []
        for lam in LAMBDAS:
            pred = k_va_e @ (proj / (evals + lam)[:, None])
            mse = float(
                ((pred - torch.nan_to_num(y_va)).square() * ok.double()).sum()
                / ok.sum().clamp(min=1)
            )
            errs.append(mse)
        lam = LAMBDAS[int(np.argmin(errs))]

        self._cache = {key: (vis, evecs.float().cpu(), evals.float().cpu(), float(lam))}
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"    {self.name}: lambda {lam} (val z-mse {min(errs):.4f})", flush=True)
        return self._cache[key]

    @torch.no_grad()
    def predict(self, x, hidden, meta, q_idx, zero_vis=None):
        vis, evecs, evals, lam = self.fit(hidden)
        x_use = x
        if zero_vis is not None and len(zero_vis):
            x_use = x.copy()
            x_use[:, zero_vis] = self.mean[zero_vis]

        evecs_d = evecs.to(self.dev)
        inv = 1.0 / (evals.to(self.dev) + lam)
        k = torch.as_tensor(
            self.kernel(x_use, None, self.tr_x, self.tr_idx, vis),
            dtype=torch.float32, device=self.dev,
        )
        k_e = k @ evecs_d
        k_e.mul_(inv[None, :])
        del k

        out = np.empty((len(x_use), len(q_idx)), dtype=np.float32)
        for start in range(0, len(q_idx), CHUNK):
            q = q_idx[start:start + CHUNK]
            z_tr = self._z_tensor(self.tr_x, self.tr_idx, q)
            pred_z = (k_e @ (evecs_d.T @ z_tr)).cpu().numpy()
            out[:, start:start + CHUNK] = from_z(pred_z, self.mean[q], self.sdz[q])

        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def dual_alpha(self, hidden, q_idx):
        vis, evecs, evals, lam = self.fit(hidden)
        evecs_d = evecs.to(self.dev)
        inv = 1.0 / (evals.to(self.dev) + lam)
        parts = []
        for start in range(0, len(q_idx), CHUNK):
            q = q_idx[start:start + CHUNK]
            y = self._z_tensor(self.tr_x, self.tr_idx, q, zero_na=True)
            proj = evecs_d.T @ y
            proj.mul_(inv[:, None])
            parts.append((evecs_d @ proj).cpu().numpy())
        alpha = np.concatenate(parts, axis=1).astype(np.float32)
        return alpha, vis, float(lam), np.flatnonzero(vis).astype(np.int64)

    @torch.no_grad()
    def primal_importance(self, vis, alpha: np.ndarray) -> np.ndarray:
        vis_idx = np.flatnonzero(vis)
        n_vis = max(len(vis_idx), 1)
        importance = np.zeros(len(vis_idx), dtype=float)
        alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=self.dev)
        for start in range(0, len(vis_idx), CHUNK):
            cols = vis_idx[start:start + CHUNK]
            z = self._z_tensor(self.tr_x, self.tr_idx, cols, zero_na=True)
            w = (z.T @ alpha_t).cpu().numpy() / n_vis
            importance[start:start + len(cols)] = np.mean(np.abs(w), axis=1)
        return importance


def female(samples: pd.DataFrame, *, use_name: bool = False) -> np.ndarray:
    """Ages/diag use sex==2; disease may prefer sex_name when present."""
    if use_name and "sex_name" in samples.columns:
        return (
            samples["sex_name"].astype(str).str.lower()
            .isin(["female", "f", "2"]).to_numpy().astype(float)
        )
    return (samples["sex"].to_numpy() == 2).astype(float)


def apply_pred(complete, universe, clock_hidden, q_idx, x, pred):
    recon = complete.copy()
    truth = x[:, q_idx]
    recon.loc[:, universe[clock_hidden]] = np.where(np.isnan(truth), np.nan, pred)
    return recon


def clock_setup(input_set_name: str, select_rows=None) -> SimpleNamespace:
    data = load_ewas_data(splits=["train", "val", "test"])
    in_mask = input_set(data.cpg, input_set_name)
    hidden = ~in_mask
    feats = clock_features(pd.Index(data.cpg["probe"]))
    clock_idx = np.unique(np.concatenate(list(feats.values())))
    clock_hidden = clock_idx[hidden[clock_idx]]
    q_idx = np.sort(clock_hidden).astype(np.int64)
    rows = select_rows(data) if select_rows is not None else data.rows("test")
    x = data.X[rows].astype(np.float32)
    model = LeanRidge(data, in_mask=in_mask)
    pred = model.predict(x, hidden, data.meta(rows), q_idx)
    samples = data.samples.iloc[rows]
    universe = data.cpg["probe"].to_numpy()
    complete = pd.DataFrame(x[:, clock_idx], index=samples["id"], columns=universe[clock_idx])
    recon = apply_pred(complete, universe, clock_hidden, q_idx, x, pred)
    return SimpleNamespace(
        data=data, model=model, hidden=hidden, feats=feats,
        clock_hidden=clock_hidden, q_idx=q_idx, rows=rows, x=x, pred=pred,
        complete=complete, recon=recon, samples=samples, universe=universe,
    )


def disease_betas(clock_df: pd.DataFrame, age: np.ndarray, dis: np.ndarray) -> pd.DataFrame:
    rows = []
    for clock in clock_df.columns:
        pred = clock_df[clock].to_numpy(float)
        ok = np.isfinite(pred) & np.isfinite(age)
        if ok.sum() < 3:
            aa = np.full_like(pred, np.nan, dtype=float)
        else:
            slope, intercept = np.polyfit(age[ok], pred[ok], 1)
            aa = pred - (slope * age + intercept)
        df = pd.DataFrame({"aa": aa, "dis": dis, "age": age}).dropna()
        if df["dis"].nunique() < 2 or len(df) < 20:
            rows.append({"clock": clock, "n": len(df), "beta_dis": np.nan, "note": "skip"})
            continue
        design = np.column_stack([df["dis"], df["age"], np.ones(len(df))])
        coef, *_ = lstsq(design, df["aa"].values, rcond=None)
        rows.append({"clock": clock, "n": int(len(df)), "beta_dis": float(coef[0])})
    return pd.DataFrame(rows)


def score_ages(complete, recon, samples):
    age = samples["age"].to_numpy(float)
    fem = female(samples)
    ages_c = clock_ages(complete, age, fem)
    ages_r = clock_ages(recon, age, fem)
    rows = [{
        "clock": clock,
        "mae_vs_complete": mae(ages_r[clock].to_numpy(), ages_c[clock].to_numpy()),
        "bias_vs_complete": float(np.nanmean(ages_r[clock] - ages_c[clock])),
        "r_ageaccel": corr(ages_r[clock].to_numpy() - age, ages_c[clock].to_numpy() - age),
    } for clock in CLOCKS]
    return pd.DataFrame(rows), ages_c, ages_r, age


def cumulative_mass(values: np.ndarray) -> pd.DataFrame:
    mag = np.abs(np.asarray(values, dtype=float))
    order = np.argsort(-mag)
    sorted_mag = mag[order]
    total = sorted_mag.sum()
    if total <= 0:
        raise ValueError("total mass is zero")
    return pd.DataFrame({
        "rank": np.arange(1, len(order) + 1),
        "index_in_input": order,
        "magnitude": sorted_mag,
        "cum_mass": np.cumsum(sorted_mag) / total,
    })


def save_cum_plot(cum_df: pd.DataFrame, title: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(cum_df["rank"], cum_df["cum_mass"], lw=1.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative L1 mass")
    ax.set_title(title)
    for k, ls in [(10, ":"), (100, "--"), (1000, "-.")]:
        if k <= len(cum_df):
            y = float(cum_df.loc[k - 1, "cum_mass"])
            ax.axvline(k, color="0.5", ls=ls, lw=1)
            ax.text(k * 1.05, min(y + 0.05, 0.95), f"k={k}: {y:.1%}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_ages(args):
    tag = (
        Path(args.input_set.split(":")[1]).stem
        if args.input_set.startswith("tsv:") else args.input_set
    )
    name = f"ridge_{tag}"
    out_dir = CLOCK_AGES / name
    out_dir.mkdir(parents=True, exist_ok=True)

    s = clock_setup(args.input_set)
    scores, ages_c, ages_r, age = score_ages(s.complete, s.recon, s.samples)
    rmse_h = rmse(s.pred, s.x[:, s.q_idx])
    base = {
        "method": name, "split": "test", "scenario": "input_set",
        "n_samples": len(s.rows), "n_hidden": int(s.hidden.sum()),
        "rmse_all_hidden": rmse_h, "z_mse_all_hidden": np.nan,
        "rmse_hidden": np.nan, "rmse_clock_cpgs": rmse_h,
    }
    rows_out = []
    for _, r in scores.iterrows():
        clock = r["clock"]
        rows_out.append({
            **base, "clock": clock,
            "n_clock_hidden": int(s.hidden[s.feats[clock]].sum()),
            "mae_vs_complete": r["mae_vs_complete"],
            "bias_vs_complete": r["bias_vs_complete"],
            "r_ageaccel": r["r_ageaccel"],
            "mae_age_complete": mae(ages_c[clock].to_numpy(), age),
            "mae_age_recon": mae(ages_r[clock].to_numpy(), age),
        })
    summary = pd.DataFrame(rows_out)
    ages = pd.concat(
        [ages_c.add_suffix("_complete"), ages_r.add_suffix("_recon")], axis=1,
    )
    ages.insert(0, "age", age)
    ages.insert(0, "scenario", "input_set")
    summary.to_csv(out_dir / "eval_ewas_test.csv", index=False)
    ages.to_csv(out_dir / "eval_ewas_test_ages.csv")
    print(summary.drop(columns=["method"]).to_string(index=False), flush=True)
    print("wrote", out_dir, flush=True)


def cmd_disease(args):
    def gse_rows(data):
        rows = np.flatnonzero(data.samples["gse"].astype(str).to_numpy() == GSE_DISEASE)
        if len(rows) < 20:
            raise SystemExit(f"too few {GSE_DISEASE} samples in EWAS: {len(rows)}")
        return rows

    s = clock_setup(args.input_set, select_rows=gse_rows)
    age = s.samples["age"].to_numpy(float)
    name_col = "disease_name" if "disease_name" in s.samples.columns else "disease"
    dis = (
        s.samples[name_col].astype(str).str.lower().str.strip()
        .map({"rheumatoid arthritis": 1.0, "control": 0.0, "ra": 1.0})
        .to_numpy()
    )
    fem = female(s.samples, use_name=True)
    df_c = disease_betas(clock_ages(s.complete, age, fem), age, dis)
    df_c["matrix"] = "complete_ewas"
    df_r = disease_betas(clock_ages(s.recon, age, fem), age, dis)
    df_r["matrix"] = "reconstructed_ridge50k"
    df_r["panel"] = args.input_set

    EVAL.mkdir(parents=True, exist_ok=True)
    path_c = EVAL / f"disease_{GSE_DISEASE}_ewas_complete_matched.csv"
    path_r = EVAL / f"disease_{GSE_DISEASE}_reconstructed_ridge50k.csv"
    df_c.to_csv(path_c, index=False)
    df_r.to_csv(path_r, index=False)
    print(df_c.merge(df_r, on="clock", suffixes=("_c", "_r")).to_string(index=False))
    print("wrote", path_c, path_r, flush=True)


def cmd_diag(args):
    out_dir = RIDGE_DIAG
    out_dir.mkdir(parents=True, exist_ok=True)
    s = clock_setup(args.input_set)
    alpha, vis, lam, vis_idx = s.model.dual_alpha(s.hidden, s.q_idx)

    dual = cumulative_mass(np.mean(np.abs(alpha), axis=1))
    dual.to_csv(out_dir / "dual_sample_cumulative.csv", index=False)
    save_cum_plot(dual, f"Dual |α| (λ={lam:g})", "Sample rank (log)",
                  out_dir / "fig_dual_cum_mass.png")

    feat = cumulative_mass(s.model.primal_importance(vis, alpha))
    feat["cpg"] = s.data.cpg["probe"].to_numpy()[vis_idx[feat["index_in_input"].to_numpy()]]
    feat["importance"] = feat["magnitude"]
    feat.to_csv(out_dir / "primal_cpg_cumulative.csv", index=False)
    feat.head(50)[["rank", "cpg", "importance", "cum_mass"]].to_csv(
        out_dir / "primal_top50_cpgs.csv", index=False
    )
    save_cum_plot(feat, "Primal mean |w|", "Panel CpG rank (log)",
                  out_dir / "fig_primal_cum_mass.png")

    def mass_at(cum_df, k):
        return float(cum_df.loc[min(k, len(cum_df)) - 1, "cum_mass"])

    summary = {
        "input_set": args.input_set, "lambda": lam,
        "n_train": int(alpha.shape[0]), "n_panel": int(len(vis_idx)),
        "n_clock_targets": int(alpha.shape[1]), "n_test": int(len(s.rows)),
        **{f"primal_cum_top{k}": mass_at(feat, k) for k in (10, 100, 1000)},
        **{f"dual_cum_top{k}": mass_at(dual, k) for k in (10, 100, 1000)},
    }

    base, _, _, _ = score_ages(s.complete, s.recon, s.samples)
    base.insert(0, "setting", "full_panel")
    parts = [base]
    ranked_vis = vis_idx[feat["index_in_input"].to_numpy()]
    rng = np.random.default_rng(0)
    for k in args.ablate_ks:
        k = int(k)
        for label, cols in [
            (f"zero_top{k}", ranked_vis[:k]),
            (f"zero_random{k}", rng.choice(vis_idx, size=min(k, len(vis_idx)), replace=False)),
        ]:
            pred = s.model.predict(s.x, s.hidden, None, s.q_idx, zero_vis=cols)
            recon_k = apply_pred(s.complete, s.universe, s.clock_hidden, s.q_idx, s.x, pred)
            ages, _, _, _ = score_ages(s.complete, recon_k, s.samples)
            ages.insert(0, "setting", label)
            parts.append(ages)

    ablate = pd.concat(parts, ignore_index=True)
    base_mae = base.set_index("clock")["mae_vs_complete"]
    ablate["delta_mae_vs_complete"] = ablate.apply(
        lambda row: float(row["mae_vs_complete"] - base_mae[row["clock"]]), axis=1,
    )
    ablate.to_csv(out_dir / "ablation_mae_vs_complete.csv", index=False)

    pivot = (
        ablate[ablate["setting"] != "full_panel"]
        .groupby("setting", as_index=False)["delta_mae_vs_complete"].mean()
    )
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(pivot["setting"], pivot["delta_mae_vs_complete"], color="steelblue")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Δ mae_vs_complete (y)")
    ax.set_title("Query-side panel ablation")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ablation_delta_mae.png", dpi=150)
    plt.close(fig)

    summary["ablation_file"] = str(out_dir / "ablation_mae_vs_complete.csv")
    pd.Series(summary).to_csv(out_dir / "summary.csv")
    print(ablate.to_string(index=False), flush=True)
    print("wrote", out_dir, flush=True)


def main():
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "data" / "clocks"))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ages = sub.add_parser("ages", help="Lean ridge → closed-loop clock ages")
    ages.add_argument("--input-set", required=True)

    disease = sub.add_parser("disease", help="RA AgeAccel complete vs recon")
    disease.add_argument("--input-set", default=DEFAULT_PANEL)

    diag = sub.add_parser("diag", help="Primal/dual mass + query-side ablation")
    diag.add_argument("--input-set", default=DEFAULT_PANEL)
    diag.add_argument("--ablate-ks", type=int, nargs="+", default=[10, 100])

    args = parser.parse_args()
    {"ages": cmd_ages, "disease": cmd_disease, "diag": cmd_diag}[args.cmd](args)


if __name__ == "__main__":
    main()
