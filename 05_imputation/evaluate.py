#!/usr/bin/env python3
"""Evaluation of the imputation methods: one task and one set of metrics for all of them
(meta and ridge in baselines.py, the MLP in mlp.py, the transformer runs scored here).

    select_cpgs   the visible CpGs and the target CpGs of an input set (or a scenario):
                  tuning CpGs (choice of lambda / early stopping), scored CpGs ("random") and
                  the target CpGs of the clocks ("clock"), with the same seed for every method
    score_rows    beta RMSE and MAE per split x CpG set (predictions clipped to [0, 1], only
                  measured values); "val64" = the first 64 val samples (train.py's validation)
    clock_eval    clock ages (config.CLOCKS, pyaging) on the complete data and on the data with
                  the target clock CpGs replaced by the predictions: MAE / bias between the two,
                  correlation of the age acceleration, MAE of each against chronological age

The transformer runs (train.py checkpoints), always with all metadata. Two target sets per run:
    own     the targets of the run's input set (every measured CpG outside it), as the
            baselines run without --common-targets (the clock ages are computed on these)
    common  only CpGs outside every input set of --common-sets (default: the input sets of
            the runs given), as baselines.py --common-targets with the same sets:
            every run is scored on the same CpGs, whatever its input set

Check of the loading: the script also recomputes train.py's own validation number (beta RMSE
over every non-visible measured CpG of the first 64 val samples, no clipping, all metadata):
for best.pt it must match the log.tsv row of the checkpoint's step. If it does not, the
model or its normalization was not rebuilt as in training.

Reads only <runs-dir>/<run>/{config.json, best.pt|last.pt, log.tsv} and the EWAS data;
writes only to --out-dir: runs_<run>.csv (same columns as baselines_*.csv), runs_check_<run>.csv,
runs_<run>_clocks.csv and runs_<run>_clock_ages.csv (one row per sample).

Usage (GPU node):
    python 05_imputation/evaluate.py --out-dir ~/epiclock_test/05_imputation/sel \
        --runs svd_qr_d32 top50k_d32 --max-samples 64 --max-cpgs 5000          # quick test
    python 05_imputation/evaluate.py --out-dir ... --runs svd_qr_d16 svd_qr_d32 ... \
        --common-sets top50k tsv:<dir>/svd_qr.tsv:50000 ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLOCK_FEATURES, CLOCKS, DATA, EWAS_BLOOD, RUNS_DIR, SEED  # noqa: E402
from data import from_z, input_set, load_ewas_data, to_z  # noqa: E402
from masks import scenario_hidden  # noqa: E402
from model import load_model, meta_to_torch  # noqa: E402

N_VAL64 = 64   # train.py: N_VAL


# --------------------------------------------------------------------------
# TASK AND METRICS (every method: baselines.py, mlp.py, the transformer runs below)
# --------------------------------------------------------------------------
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


def z_block(data, rows, cols):
    """z-scores of the given rows x columns of data.X (float32, NaN = not measured)."""
    return to_z(data.X[np.ix_(rows, cols)], data.mean[cols], data.sdz[cols])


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


def rmse(a, b):
    return float(np.sqrt(np.nanmean((a - b) ** 2)))


def clock_eval(method, param, preds, data, evals, q_idx, cols):
    """Clock ages per split with the target clock CpGs reconstructed (cols["clock"] of q_idx)
    against the complete data. preds: split -> samples x q_idx z-scores. Only measured truth
    values are replaced; CpGs a sample does not measure are left to pyaging's own fill in both.
    Returns (one row per split x clock, clock ages per sample)."""
    feats = clock_features(pd.Index(data.cpg["probe"]))
    clock_all = np.unique(np.concatenate([feats[c] for c in CLOCKS]))
    c = cols["clock"]
    q_clock = q_idx[c]
    universe = data.cpg["probe"].to_numpy()
    rows_out, ages_out = [], []
    for s, rows in evals.items():
        samples = data.samples.iloc[rows]
        age = samples["age"].to_numpy(float)
        female = (samples["sex"].to_numpy() == 2).astype(float)
        complete = pd.DataFrame(data.X[np.ix_(rows, clock_all)].astype(np.float32),
                                index=samples["id"].to_numpy(), columns=universe[clock_all])
        truth = complete[universe[q_clock]].to_numpy()
        pred = from_z(preds[s][:, c], data.mean[q_clock], data.sdz[q_clock])
        recon = complete.copy()
        recon.loc[:, universe[q_clock]] = np.where(np.isnan(truth), np.nan, pred)
        a_comp, a_rec = clock_ages(complete, age, female), clock_ages(recon, age, female)
        for k in CLOCKS:
            comp, rec = a_comp[k].to_numpy(), a_rec[k].to_numpy()
            rows_out.append({"method": method, "param": param, "eval_set": s, "clock": k,
                             "n_samples": len(rows),
                             "n_clock_hidden": int(np.isin(feats[k], q_clock).sum()),
                             "mae_vs_complete": mae(rec, comp),
                             "bias_vs_complete": float(np.nanmean(rec - comp)),
                             "r_ageaccel": corr(rec - age, comp - age),
                             "mae_age_complete": mae(comp, age), "mae_age_recon": mae(rec, age)})
        ages = pd.concat([a_comp.add_suffix("_complete"), a_rec.add_suffix("_recon")], axis=1)
        ages.insert(0, "age", age)
        ages.insert(0, "eval_set", s)
        ages.insert(0, "method", method)
        ages_out.append(ages)
    return pd.DataFrame(rows_out), pd.concat(ages_out)


# --------------------------------------------------------------------------
# TRANSFORMER RUNS (train.py checkpoints)
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="run folders in --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--ckpt", default="best", choices=["best", "last"])
    p.add_argument("--common-sets", nargs="*", default=None,
                   help="input sets whose union is excluded from the common targets "
                        "(default: the input sets of --runs)")
    p.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    p.add_argument("--max-cpgs", type=int, default=50_000, help="as baselines.py")
    p.add_argument("--tune-cpgs", type=int, default=5_000, help="as baselines.py")
    p.add_argument("--max-samples", type=int, default=0, help="first N samples per split (tests)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--skip-clocks", action="store_true", help="no clock ages (quick tests)")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


def amp_dtype_of(cfg: dict) -> torch.dtype:
    """Autocast dtype of the training run (config.json; older runs: fp16)."""
    return torch.bfloat16 if "bfloat16" in str(cfg.get("amp_dtype", "")) else torch.float16


@torch.no_grad()
def predict_run(model, data, rows, q_all, batch, amp_dtype, check_rows):
    """z-score predictions of CpGs q_all for `rows` (all metadata), plus train.py's validation
    numbers (sum of squared beta errors over every non-visible measured CpG, no clipping, and
    count) over the first `check_rows` rows."""
    dev = model.mean.device
    vis_idx = model.visible_idx(torch.zeros_like(model.in_mask))
    visible = torch.zeros_like(model.in_mask)
    visible[vis_idx] = True
    mean, sdz = model.mean, model.sdz
    q = torch.as_tensor(q_all, device=dev)
    out = np.empty((len(rows), len(q_all)), np.float32)
    se_b, se_z, n = 0.0, 0.0, 0.0
    for a in range(0, len(rows), batch):
        r = rows[a:a + batch]
        x = torch.as_tensor(data.X[r].astype(np.float32), device=dev)
        z = (x - mean) / sdz
        meta = meta_to_torch(data.meta(r), dev)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
            pred = model(z[:, vis_idx], vis_idx, meta).float()
        out[a:a + len(r)] = pred[:, q].cpu().numpy()
        k = min(len(r), max(check_rows - a, 0))
        if k:
            lm = (~torch.isnan(z[:k]) & ~visible[None]).float()
            d = pred[:k] - torch.nan_to_num(z[:k])
            se_z += float((d ** 2 * lm).sum())
            se_b += float(((d * sdz) ** 2 * lm).sum())
            n += float(lm.sum())
    return out, math.sqrt(se_b / max(n, 1)), se_z / max(n, 1)


def log_row(run_dir: Path, step: int):
    """The log.tsv row of a step: train loss, val z-MSE, val beta RMSE (or None)."""
    log = pd.read_csv(run_dir / "log.tsv", sep="\t", header=None,
                      names=["step", "train_loss", "val_zmse", "val_beta_rmse"])
    row = log[log["step"] == step]
    return None if row.empty else row.iloc[0]


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu (no GPU)'}",
          flush=True)
    t_start = time.time()
    cfgs = {r: json.loads((args.runs_dir / r / "config.json").read_text()) for r in args.runs}
    for r, c in cfgs.items():
        if c["input_set"] == "all":
            raise SystemExit(f"{r}: input set 'all' has no fixed targets")
    common_sets = args.common_sets if args.common_sets is not None else \
        list(dict.fromkeys(c["input_set"] for c in cfgs.values()))

    data = load_ewas_data(args.data_dir, splits=sorted({"val", *args.splits}))
    evals = {s: data.rows(s) for s in args.splits}
    if args.max_samples:
        evals = {s: r[:args.max_samples] for s, r in evals.items()}
    exclude = common_exclude(data, common_sets)
    print(f"common targets: outside {len(common_sets)} input sets "
          f"({', '.join(set_tag(s) for s in common_sets)}; union {int(exclude.sum())} CpGs)",
          flush=True)

    checks = []
    for run in args.runs:
        t0 = time.time()
        cfg, run_dir = cfgs[run], args.runs_dir / run
        spec = cfg["input_set"]
        in_mask = input_set(data.cpg, spec)
        model, ck = load_model(run_dir / f"{args.ckpt}.pt", data.cpg, in_mask, data.mean,
                               data.sdz, device=dev)
        if ck.get("input_set") != spec:
            raise SystemExit(f"{run}: checkpoint input set {ck.get('input_set')} != config {spec}")
        step, amp = int(ck["step"]), amp_dtype_of(cfg)
        tasks = {}
        for name, exc in [("own", None), ("common", exclude)]:
            _, q_idx, cols, info = select_cpgs(data, spec, None, args.tune_cpgs, args.max_cpgs, exc)
            tasks[name] = (q_idx, cols)
            print(f"\n=== {run} ({set_tag(spec)}, {args.ckpt}.pt step {step}, d={cfg['d']}) "
                  f"{name} targets: {info}", flush=True)
        q_all = np.unique(np.concatenate([t[0] for t in tasks.values()]))

        method, param = "model", f"{run}@{step}"
        results = []
        t1 = time.time()
        preds = {}
        for s, rows in evals.items():
            n_check = N_VAL64 if s == "val" else 0
            preds[s], chk_b, chk_z = predict_run(model, data, rows, q_all, args.batch, amp,
                                                 n_check)
            if s == "val":
                lr = log_row(run_dir, step)
                checks.append({"run": run, "ckpt": args.ckpt, "step": step, "meta": True,
                               "val64_beta_rmse": chk_b, "val64_zmse": chk_z,
                               "log_beta_rmse": None if lr is None else lr["val_beta_rmse"],
                               "log_zmse": None if lr is None else lr["val_zmse"],
                               "ckpt_val_zmse": ck.get("val")})
                print(f"  {method}: train.py check on val64: beta rmse {chk_b:.5f} "
                      f"(log {checks[-1]['log_beta_rmse']}), z-mse {chk_z:.5f} "
                      f"(log {checks[-1]['log_zmse']})", flush=True)
        sec = time.time() - t1
        pos = {c: i for i, c in enumerate(q_all)}
        task_preds = {}
        for name, (q_idx, cols) in tasks.items():
            sel = np.array([pos[c] for c in q_idx])
            p = {s: preds[s][:, sel] for s in evals}
            task_preds[name] = p
            truth = {s: data.X[np.ix_(r, q_idx)].astype(np.float32) for s, r in evals.items()}
            rows_ = score_rows(method, param, p, truth, data.mean[q_idx],
                               data.sdz[q_idx], cols, sec)
            for x in rows_:
                x["targets"] = name
            results += rows_
        print(f"  {method}: predicted {sum(len(r) for r in evals.values())} samples in {sec:.0f}s",
              flush=True)

        res = pd.DataFrame(results)
        res.insert(0, "scenario", "none")
        res.insert(0, "input_set", set_tag(spec))
        res.insert(2, "n_visible", int(model.n_in))
        res.insert(0, "run", run)
        res.to_csv(args.out_dir / f"runs_{run}.csv", index=False)
        pd.DataFrame([c for c in checks if c["run"] == run]).to_csv(
            args.out_dir / f"runs_check_{run}.csv", index=False)
        print(res.pivot_table(index=["method", "targets"], columns=["eval_set", "cpgs"],
                              values="rmse", sort=False).round(4).to_string())
        if not args.skip_clocks:
            q_idx, cols = tasks["own"]
            clk, ages = clock_eval(method, param, task_preds["own"], data, evals, q_idx, cols)
            clk.insert(0, "input_set", set_tag(spec))
            clk.insert(0, "run", run)
            clk.to_csv(args.out_dir / f"runs_{run}_clocks.csv", index=False)
            ages.to_csv(args.out_dir / f"runs_{run}_clock_ages.csv")
            print(clk.drop(columns=["run", "input_set", "method", "param"]).round(3).to_string(index=False))
        print(f"  {run} done in {time.time() - t0:.0f}s", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nwrote {args.out_dir}/runs_*.csv | total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
