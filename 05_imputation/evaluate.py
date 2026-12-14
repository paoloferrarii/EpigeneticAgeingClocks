#!/usr/bin/env python3
"""Evaluate a trained model or a baseline: CpG reconstruction and effect on the clocks.

For every evaluated split and scenario (masks.scenario_hidden), the hidden CpGs are removed
from the input and reconstructed. Metrics (one row per split x scenario x clock):
  rmse_hidden      beta RMSE on a random subset (--max-cpgs) of the hidden CpGs
  rmse_clock_cpgs  beta RMSE on the hidden CpGs used by the clocks
  clocks           clock(complete data) vs clock(data with hidden CpGs reconstructed):
                   mae / bias between the two, correlation of the age acceleration
                   (clock - chronological age) between the two, and both MAEs vs age.
Split "real" (EPIC, config.REAL_CASE): the hidden CpGs are those the dataset does not measure.
There is no complete data, so the clocks with reconstruction are compared with the clocks with
pyaging's own fill (missing features left out), both against chronological age.

Writes RUNS_DIR/<name>/eval_<split>.csv and the per-sample clock ages eval_<split>_ages.csv.

Usage:
    python 05_imputation/evaluate.py --method b_all                  # model run (best.pt)
    python 05_imputation/evaluate.py --method b_all --no-meta        # same model, no metadata
    python 05_imputation/evaluate.py --method ridge                  # median knn ridge
    python 05_imputation/evaluate.py --method b_all --splits test heldout real
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLOCK_FEATURES, CLOCKS, DATA, EWAS_BLOOD, RUNS_DIR, SCENARIOS, WORK_DIR  # noqa: E402
from data import input_set, load_data, load_ewas_data  # noqa: E402
from masks import scenario_hidden  # noqa: E402

BASELINES = ["median", "knn", "ridge"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, help=f"model run name or one of {BASELINES}")
    p.add_argument("--ckpt", default="best", choices=["best", "last"])
    p.add_argument("--no-meta", action="store_true", help="model: hide all metadata")
    p.add_argument("--splits", nargs="+", default=["test"])
    p.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    p.add_argument("--input-set", default=None,
                   help="baselines: restrict input CpGs (e.g. top50k or tsv:<path>:50000)")
    p.add_argument("--max-cpgs", type=int, default=50_000,
                   help="hidden CpGs scored for RMSE (0 = all measured hidden CpGs)")
    p.add_argument("--max-samples", type=int, default=0,
                   help="cap evaluated samples per split (0 = all; e.g. 64 to match train.py val)")
    p.add_argument("--skip-clocks", action="store_true")
    p.add_argument("--dataset", default="gse", choices=["gse", "ewas"],
                   help="gse: old standardized datasets; ewas: EWAS blood splits")
    p.add_argument("--work-dir", type=Path, default=WORK_DIR)
    p.add_argument("--ewas-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


# --------------------------------------------------------------------------
# CLOCKS
# --------------------------------------------------------------------------
def clock_features(universe: pd.Index) -> dict[str, np.ndarray]:
    feat = pd.read_csv(CLOCK_FEATURES)
    out = {}
    for clock in CLOCKS:
        names = feat.loc[feat["clock"] == clock, "feature"].astype(str)
        idx = universe.get_indexer(names)
        out[clock] = idx[idx >= 0]
    return out


def clock_ages(beta: pd.DataFrame, age: np.ndarray, female: np.ndarray) -> pd.DataFrame:
    """pyaging ages for CLOCKS. beta: samples x CpG (NaN = not measured)."""
    os.environ.setdefault("HF_HUB_CACHE", str(DATA / "clocks"))
    import pyaging as pya

    df = beta.loc[:, beta.notna().any()].copy()   # unmeasured CpGs: left to pyaging's own fill
    df["age"] = age
    df["female"] = female
    adata = pya.pp.df_to_adata(df, metadata_cols=["age", "female"],
                               imputer_strategy="mean", verbose=False)
    pya.pred.predict_age(adata, CLOCKS, verbose=False)
    return adata.obs.loc[beta.index, CLOCKS].astype(float)


def corr(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan


def mae(a, b):
    return float(np.nanmean(np.abs(a - b)))


# --------------------------------------------------------------------------
# PREDICTORS
# --------------------------------------------------------------------------
def make_predictor(args, data):
    if args.method in BASELINES:
        from baselines import make_baseline

        in_mask = input_set(data.cpg, args.input_set) if args.input_set else None
        base = make_baseline(args.method, data, in_mask=in_mask)
        tag = f"_{Path(args.input_set.split(':')[1]).stem}" if (args.input_set and args.input_set.startswith("tsv:")) else (f"_{args.input_set}" if args.input_set else "")
        return base.predict, args.method + tag, in_mask
    import torch

    from model import load_model, reconstruct

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = RUNS_DIR / args.method / f"{args.ckpt}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    in_mask = input_set(data.cpg, ck["input_set"])
    model, _ = load_model(path, data.cpg, in_mask, data.mean, data.sdz, dev)
    use_meta = not args.no_meta
    name = args.method + ("" if use_meta else "_nometa")

    def predict(x, hidden, meta, q_idx):
        return reconstruct(model, x, hidden, meta, q_idx, use_meta=use_meta)
    return predict, name, in_mask


# --------------------------------------------------------------------------
# EVALUATION
# --------------------------------------------------------------------------
def rmse(pred, truth):
    ok = ~np.isnan(truth)
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2))) if ok.any() else np.nan


def z_mse(pred, truth, mean, sdz):
    ok = ~np.isnan(truth)
    if not ok.any():
        return np.nan
    diff = (pred - truth) / sdz[None, :]
    return float(np.mean(diff[ok] ** 2))


def evaluate_scenario(predict, data, rows, hidden, scen, feats, args, rng):
    x = data.X[rows].astype(np.float32)
    meta = data.meta(rows)
    measured = ~np.isnan(x).all(axis=0)
    clock_idx = np.unique(np.concatenate(list(feats.values()))) if feats else np.array([], int)
    clock_hidden = clock_idx[hidden[clock_idx]]
    cand = np.setdiff1d(np.flatnonzero(hidden & measured), clock_hidden)
    if args.max_cpgs > 0 and len(cand) > args.max_cpgs:
        sub = rng.choice(cand, size=args.max_cpgs, replace=False)
    else:
        sub = cand
    q_idx = np.concatenate([np.sort(sub), clock_hidden]).astype(np.int64)
    print(f"  {scen}: {hidden.sum()} hidden CpGs, scoring {len(q_idx)} "
          f"({len(clock_hidden)} clock CpGs) on {len(rows)} samples", flush=True)
    pred = predict(x, hidden, meta, q_idx)
    truth = x[:, q_idx]
    base = {"scenario": scen, "n_samples": len(rows), "n_hidden": int(hidden.sum()),
            "rmse_all_hidden": rmse(pred, truth),
            "z_mse_all_hidden": z_mse(pred, truth, data.mean[q_idx], data.sdz[q_idx]),
            "rmse_hidden": rmse(pred[:, :len(sub)], truth[:, :len(sub)]),
            "rmse_clock_cpgs": rmse(pred[:, len(sub):], truth[:, len(sub):])}
    if args.skip_clocks or not feats:
        return [base], None

    samples = data.samples.iloc[rows]
    age = samples["age"].to_numpy(float)
    female = (samples["sex"].to_numpy() == 2).astype(float)
    universe = data.cpg["probe"].to_numpy()
    cols = universe[clock_idx]
    complete = pd.DataFrame(x[:, clock_idx], index=samples["id"].to_numpy(), columns=cols)
    recon = complete.copy()
    p_clock = pred[:, len(sub):]
    t_clock = truth[:, len(sub):]
    fill = np.where(np.isnan(t_clock), np.nan, p_clock)      # only where truth exists
    recon.loc[:, universe[clock_hidden]] = fill
    a_comp = clock_ages(complete, age, female)
    a_rec = clock_ages(recon, age, female)

    out = []
    for c in CLOCKS:
        comp, rec = a_comp[c].to_numpy(), a_rec[c].to_numpy()
        out.append({**base, "clock": c, "n_clock_hidden": int(hidden[feats[c]].sum()),
                    "mae_vs_complete": mae(rec, comp), "bias_vs_complete": float(np.nanmean(rec - comp)),
                    "r_ageaccel": corr(rec - age, comp - age),
                    "mae_age_complete": mae(comp, age), "mae_age_recon": mae(rec, age)})
    ages = pd.concat([a_comp.add_suffix("_complete"), a_rec.add_suffix("_recon")], axis=1)
    ages.insert(0, "age", age)
    ages.insert(0, "scenario", scen)
    return out, ages


def evaluate_real(predict, data, rows, feats, args):
    """EPIC data: reconstruct the clock CpGs it does not measure; compare with chrono age."""
    out, all_ages = [], []
    for gse, sub_rows in data.samples.iloc[rows].groupby("gse").groups.items():
        r = np.asarray(sub_rows)            # samples index == row of data.X (load_data)
        x = data.X[r].astype(np.float32)
        hidden = np.isnan(x).all(axis=0)
        samples = data.samples.iloc[r]
        age = samples["age"].to_numpy(float)
        female = (samples["sex"].to_numpy() == 2).astype(float)
        clock_idx = np.unique(np.concatenate(list(feats.values())))
        clock_hidden = clock_idx[hidden[clock_idx]]
        print(f"  {gse}: {hidden.sum()} CpGs not measured, {len(clock_hidden)} of them in clocks",
              flush=True)
        pred = predict(x, hidden, data.meta(r), clock_hidden)
        universe = data.cpg["probe"].to_numpy()
        default = pd.DataFrame(x[:, clock_idx], index=samples["id"].to_numpy(),
                               columns=universe[clock_idx])
        default = default.drop(columns=universe[clock_hidden])          # pyaging fills them
        recon = pd.DataFrame(x[:, clock_idx], index=default.index, columns=universe[clock_idx])
        recon.loc[:, universe[clock_hidden]] = pred
        a_def, a_rec = clock_ages(default, age, female), clock_ages(recon, age, female)
        for c in CLOCKS:
            d, rc = a_def[c].to_numpy(), a_rec[c].to_numpy()
            out.append({"scenario": f"real_{gse}", "n_samples": len(r), "n_hidden": int(hidden.sum()),
                        "clock": c, "n_clock_hidden": int(hidden[feats[c]].sum()),
                        "mae_age_default": mae(d, age), "mae_age_recon": mae(rc, age),
                        "r_default": corr(d, age), "r_recon": corr(rc, age),
                        "bias_default": float(np.nanmean(d - age)),
                        "bias_recon": float(np.nanmean(rc - age))})
        ages = pd.concat([a_def.add_suffix("_default"), a_rec.add_suffix("_recon")], axis=1)
        ages.insert(0, "age", age)
        ages.insert(0, "scenario", f"real_{gse}")
        all_ages.append(ages)
    return out, (pd.concat(all_ages) if all_ages else None)


def main():
    args = parse_args()
    extra = {"train", "val"} if args.method == "ridge" else ({"train"} if args.method in BASELINES else set())
    need = set(args.splits) | extra
    if args.dataset == "ewas":
        data = load_ewas_data(args.ewas_dir, splits=sorted(need))
    else:
        data = load_data(args.work_dir, splits=sorted(need))
    predict, name, in_mask = make_predictor(args, data)
    feats = clock_features(pd.Index(data.cpg["probe"]))
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"method {name} | dataset {args.dataset} | clocks: " +
          ", ".join(f"{c} {len(v)} CpGs" for c, v in feats.items()))

    for split in args.splits:
        rows = data.rows(split)
        if args.max_samples > 0:
            rows = rows[:args.max_samples]
        if not len(rows):
            print(f"[{split}] no samples, skipped")
            continue
        print(f"[{split}]")
        if split == "real":
            res, ages = evaluate_real(predict, data, rows, feats, args)
        else:
            res, ages = [], []
            for scen in args.scenarios:
                rng = np.random.default_rng(0)
                if scen == "input_set":
                    if in_mask is None:
                        raise ValueError("scenario 'input_set' requires a model with an input_set")
                    hidden = ~in_mask
                else:
                    hidden = scenario_hidden(scen, data.cpg)
                r, a = evaluate_scenario(predict, data, rows, hidden, scen, feats, args, rng)
                res += r
                if a is not None:
                    ages.append(a)
            ages = pd.concat(ages) if ages else None
        df = pd.DataFrame(res)
        df.insert(0, "method", name)
        df.insert(1, "split", split)
        suffix = f"ewas_{split}" if args.dataset == "ewas" else split
        df.to_csv(out_dir / f"eval_{suffix}.csv", index=False)
        if ages is not None:
            ages.to_csv(out_dir / f"eval_{suffix}_ages.csv")
        print(df.drop(columns=["method"]).to_string(index=False))
        print("wrote", out_dir / f"eval_{suffix}.csv")


if __name__ == "__main__":
    main()
