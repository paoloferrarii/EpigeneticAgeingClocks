#!/usr/bin/env python3
"""Evaluation of the imputers on one split: the numbers of the report, the same for every method.

evaluate() only receives the predicted z-scores of the target CpGs, so it does not know which
method made them: main() calls it on the trained models (MLP, transformer),
ridge_meta_regressions.py on the two regressions.

Reconstruction, over every measured value of the target CpGs (predictions clipped to [0, 1]):
    beta_rmse     root mean squared error of the beta values
    z_mse         mean squared error after dividing by the train sd of each CpG
Clocks (config.CLOCKS, computed with pyaging):
    mae_<clock>   mean absolute difference, in years, between the age on the true vector and the
                  age after replacing the target clock CpGs with the predictions

Written in --out-dir (default results/imputation/):
    <run>.csv             one row with the numbers above
    <run>_clock_ages.csv  one row per sample: age, clock ages on the true (_complete) and on the
                          reconstructed (_recon) vector, for the figures

Usage (GPU node):
    python 05_imputation/evaluate.py --runs svd_qr_d16 mlp_svd_qr_50k
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLOCK_FEATURES, CLOCKS, DATA, EWAS_BLOOD, RESULTS_DIR, RUNS_DIR  # noqa: E402
from dataset import (MethylationData, MethylationDataset, from_z, load_panel,  # noqa: E402
                     parse_panel)
from mlp import MLPImputer  # noqa: E402
from transformer import TransformerImputer  # noqa: E402

MODELS = {cls.name: cls for cls in (MLPImputer, TransformerImputer)}
BLOCK = 8192      # target CpGs per block in reconstruction_error


# --------------------------------------------------------------------------
# METRICS (shared with ridge_meta_regressions.py)
# pred_z: predicted z-scores, samples x target CpGs, in the order of ds.rows and ds.target_idx
# --------------------------------------------------------------------------
def reconstruction_error(pred_z: np.ndarray, ds: MethylationDataset) -> dict[str, float]:
    """beta RMSE and z-MSE over the measured values of the target CpGs."""
    se_beta, se_z, n = 0.0, 0.0, 0
    for a in range(0, len(ds.target_idx), BLOCK):
        cols = ds.target_idx[a:a + BLOCK]
        true = ds.X[np.ix_(ds.rows, cols)].astype(np.float32)
        err = (from_z(pred_z[:, a:a + BLOCK], ds.mean[cols], ds.sdz[cols]) - true).astype(np.float64)
        se_beta += np.nansum(err ** 2)
        se_z += np.nansum((err / ds.sdz[cols]) ** 2)
        n += int((~np.isnan(err)).sum())
    return {"beta_rmse": float(np.sqrt(se_beta / n)), "z_mse": float(se_z / n)}


def clock_cpgs(universe: pd.Index) -> np.ndarray:
    """Positions in the universe of the CpGs used by at least one clock."""
    feat = pd.read_csv(CLOCK_FEATURES)
    idx = universe.get_indexer(feat.loc[feat["clock"].isin(CLOCKS), "feature"].astype(str))
    return np.unique(idx[idx >= 0])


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


def clock_error(pred_z: np.ndarray, data: MethylationData,
                ds: MethylationDataset) -> tuple[dict[str, float], pd.DataFrame]:
    """Clock ages on the true vector against those with the target clock CpGs reconstructed.
    Clock CpGs of the panel keep their measured value, and a value that was not measured is left
    to pyaging's own fill in both vectors. Returns (error of each clock, ages per sample)."""
    probes = pd.Index(data.cpg["probe"])
    clock_idx = clock_cpgs(probes)
    samples = data.samples.iloc[ds.rows]
    age = samples["age"].to_numpy(float)
    female = (samples["sex"].to_numpy() == 2).astype(float)

    true = data.X[np.ix_(ds.rows, clock_idx)].astype(np.float32)
    recon = true.copy()
    is_target = np.isin(clock_idx, ds.target_idx)
    cols = clock_idx[is_target]
    pred = from_z(pred_z[:, np.searchsorted(ds.target_idx, cols)], ds.mean[cols], ds.sdz[cols])
    recon[:, is_target] = np.where(np.isnan(true[:, is_target]), np.nan, pred)

    ids = samples["id"].to_numpy()
    ages_true, ages_recon = (clock_ages(pd.DataFrame(x, index=ids, columns=probes[clock_idx]),
                                        age, female) for x in (true, recon))
    errors = {f"mae_{c}": float((ages_recon[c] - ages_true[c]).abs().mean()) for c in CLOCKS}
    ages = pd.concat([ages_true.add_suffix("_complete"), ages_recon.add_suffix("_recon")], axis=1)
    ages.insert(0, "age", age)
    return errors, ages


def evaluate(pred_z: np.ndarray, data: MethylationData,
             ds: MethylationDataset) -> tuple[dict[str, float], pd.DataFrame]:
    """All the metrics of one method, and its clock ages per sample."""
    errors, ages = clock_error(pred_z, data, ds)
    return {**reconstruction_error(pred_z, ds), **errors}, ages


def write_results(out_dir: Path, name: str, info: dict, metrics: dict, ages: pd.DataFrame) -> None:
    """<name>.csv (info = the columns that identify the method) and <name>_clock_ages.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"name": name, **info, **metrics}]).to_csv(out_dir / f"{name}.csv", index=False)
    ages.to_csv(out_dir / f"{name}_clock_ages.csv", index_label="sample")
    print(f"{name}: " + " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)


# --------------------------------------------------------------------------
# TRAINED MODELS
# --------------------------------------------------------------------------
def read_config(run_dir: Path) -> tuple[str, str, torch.dtype | None]:
    """(model name, panel, autocast dtype of the training) from the config.json of a run."""
    cfg = json.loads((run_dir / "config.json").read_text())
    if "input_set" in cfg:      # first transformer runs: flat config, without the model name
        model, panel = TransformerImputer.name, cfg["input_set"]
    else:
        model, panel = cfg["model"], cfg["panel"]
    dtypes = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}
    return model, panel, dtypes.get(cfg.get("amp_dtype"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run folders in --runs-dir (train.py)")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = MethylationData.load(args.data_dir, splits=[args.split])
    for run in args.runs:
        run_dir = args.runs_dir / run
        model_name, panel, amp_dtype = read_config(run_dir)
        ranking, k = parse_panel(panel)
        ds = MethylationDataset(data, args.split, load_panel(data.cpg, ranking, k))
        model = MODELS[model_name].load(run_dir / "best.pt", ds, device=dev)
        pred_z = model.predict(DataLoader(ds, batch_size=args.batch),
                               amp_dtype if dev.type == "cuda" else None)
        metrics, ages = evaluate(pred_z, data, ds)
        info = {"method": model_name, "ranking": Path(ranking).stem, "k": k, "split": args.split}
        write_results(args.out_dir, run, info, metrics, ages)


if __name__ == "__main__":
    main()
