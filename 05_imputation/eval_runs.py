#!/usr/bin/env python3
"""Score trained imputation runs (train.py checkpoints) on exactly the task of
classical_baselines.py, so that a run and the baselines of its input set compare row by row:
same visible CpGs (the run's input set, always visible), same tuning / scored / clock target
CpGs (classical_baselines.select_cpgs, same seed), same val samples, same metrics (beta RMSE
and MAE, predictions clipped to [0, 1], only measured values).

Two target sets per run:
    own     the targets of the run's input set (every measured CpG outside it), as the
            baselines run without --common-targets
    common  only CpGs outside every input set of --common-sets (default: the input sets of
            the runs given), as classical_baselines.py --common-targets with the same sets:
            every run is scored on the same CpGs, whatever its input set

Check of the loading: the script also recomputes train.py's own validation number (beta RMSE
over every non-visible measured CpG of the first 64 val samples, no clipping, all metadata):
for best.pt it must match the log.tsv row of the checkpoint's step. If it does not, the
model or its normalization was not rebuilt as in training.

Metadata: the runs are trained with metadata (randomly dropped, meta_drop); --meta yes scores
them with all metadata, no with none (as the CpG-only baselines), both does both.

Reads only <runs-dir>/<run>/{config.json, best.pt|last.pt, log.tsv} and the EWAS data;
writes only to --out-dir: runs_<run>.csv (same columns as baselines_*.csv) and runs_check_<run>.csv.

Usage (GPU node):
    python 05_imputation/eval_runs.py --out-dir ~/epiclock_test/05_imputation/sel \
        --runs svd_qr_d32 top50k_d32 --max-samples 64 --max-cpgs 5000          # quick test
    python 05_imputation/eval_runs.py --out-dir ... --runs svd_qr_d16 svd_qr_d32 ... \
        --common-sets top50k tsv:<dir>/svd_qr.tsv:50000 ...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classical_baselines import common_exclude, score_rows, select_cpgs, set_tag  # noqa: E402
from config import EWAS_BLOOD, RUNS_DIR  # noqa: E402
from data import input_set, load_ewas_data  # noqa: E402
from model import load_model, meta_to_torch  # noqa: E402

N_VAL64 = 64   # train.py: N_VAL


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, help="run folders in --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--ckpt", default="best", choices=["best", "last"])
    p.add_argument("--common-sets", nargs="*", default=None,
                   help="input sets whose union is excluded from the common targets "
                        "(default: the input sets of --runs)")
    p.add_argument("--meta", default="yes", choices=["yes", "no", "both"])
    p.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    p.add_argument("--max-cpgs", type=int, default=50_000, help="as classical_baselines.py")
    p.add_argument("--tune-cpgs", type=int, default=5_000, help="as classical_baselines.py")
    p.add_argument("--max-samples", type=int, default=0, help="first N samples per split (tests)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


def amp_dtype_of(cfg: dict) -> torch.dtype:
    """Autocast dtype of the training run (config.json; older runs: fp16)."""
    return torch.bfloat16 if "bfloat16" in str(cfg.get("amp_dtype", "")) else torch.float16


@torch.no_grad()
def predict(model, data, rows, q_all, use_meta, batch, amp_dtype, check_rows):
    """z-score predictions of CpGs q_all for `rows`, plus train.py's validation numbers
    (sum of squared beta errors over every non-visible measured CpG, no clipping, and count)
    over the first `check_rows` rows."""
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
        meta = meta_to_torch(data.meta(r), dev, use_meta)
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
            raise SystemExit(f"{r}: input set 'all' has no fixed targets; use evaluate.py scenarios")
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

        metas = {"yes": [True], "no": [False], "both": [True, False]}[args.meta]
        results = []
        for use_meta in metas:
            method = "model" if use_meta else "model_nometa"
            t1 = time.time()
            preds = {}
            for s, rows in evals.items():
                n_check = N_VAL64 if s == "val" else 0
                preds[s], chk_b, chk_z = predict(model, data, rows, q_all, use_meta, args.batch,
                                                 amp, n_check)
                if s == "val":
                    lr = log_row(run_dir, step)
                    checks.append({"run": run, "ckpt": args.ckpt, "step": step, "meta": use_meta,
                                   "val64_beta_rmse": chk_b, "val64_zmse": chk_z,
                                   "log_beta_rmse": None if lr is None else lr["val_beta_rmse"],
                                   "log_zmse": None if lr is None else lr["val_zmse"],
                                   "ckpt_val_zmse": ck.get("val")})
                    print(f"  {method}: train.py check on val64: beta rmse {chk_b:.5f} "
                          f"(log {checks[-1]['log_beta_rmse']}), z-mse {chk_z:.5f} "
                          f"(log {checks[-1]['log_zmse']})", flush=True)
            sec = time.time() - t1
            pos = {c: i for i, c in enumerate(q_all)}
            for name, (q_idx, cols) in tasks.items():
                sel = np.array([pos[c] for c in q_idx])
                p = {s: preds[s][:, sel] for s in evals}
                truth = {s: data.X[np.ix_(r, q_idx)].astype(np.float32) for s, r in evals.items()}
                rows_ = score_rows(method, f"{run}@{step}", p, truth, data.mean[q_idx],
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
        print(f"  {run} done in {time.time() - t0:.0f}s", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nwrote {args.out_dir}/runs_*.csv | total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
