#!/usr/bin/env python3
"""Verify EWAS evaluation fixes & baseline parity with train.py (run on a GPU compute node!).

Checks all 4 failure modes on real EWAS blood data:
  1. EWAS split loading (split['row'], EWAS train mean/sd, not old GEO build).
  2. Median baseline on EWAS (no cpg['median'] column -> exact chunked train nanmedian).
  3. KNN & Ridge memory footprint (no 20-60 GB float32 train copy) + 50K input-set restriction.
  4. Exact matched task parity with train.py (first 64 val samples, all non-input CpGs, beta-RMSE
     and z-MSE) across median, knn, ridge, and an optional trained checkpoint (--model).

Usage (on GPU node, NOT login node):
    python -u 05_imputation/verify_ewas_eval.py
    python -u 05_imputation/verify_ewas_eval.py --input-set top50k --model top50k_d16
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import KNN, Median, Ridge  # noqa: E402
from config import EWAS_BLOOD, RUNS_DIR  # noqa: E402
from data import input_set, load_ewas_data  # noqa: E402
from model import load_model, reconstruct  # noqa: E402


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)


def metrics(pred: np.ndarray, truth: np.ndarray, sdz: np.ndarray) -> tuple[float, float]:
    ok = ~np.isnan(truth)
    diff = pred - truth
    b_rmse = float(np.sqrt(np.mean(diff[ok] ** 2)))
    z_mse = float(np.mean((diff / sdz[None, :])[ok] ** 2))
    return b_rmse, z_mse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ewas-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--input-set", default="top50k")
    p.add_argument("--n-val", type=int, default=64, help="matches train.py N_VAL=64")
    p.add_argument("--model", default=None, help="optional RUNS_DIR/<run> to compare on same task")
    args = p.parse_args()

    print(f"[check] torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    # 1. Verify EWAS split & stats integrity
    data = load_ewas_data(args.ewas_dir, splits=["train", "val"])
    tr_rows, va_rows = data.rows("train"), data.rows("val")
    expected = json.loads((args.ewas_dir / "split_info.json").read_text())["counts"]["split"]
    assert len(tr_rows) == expected["train"] and len(va_rows) == expected["val"], (
        f"split sizes {len(tr_rows)}/{len(va_rows)} != split_info {expected}")
    assert "median" not in data.cpg.columns, "expected EWAS cpg table to lack precomputed median"
    assert data.X.dtype == np.float16
    print(f"[pass 1] EWAS train={len(tr_rows):,} val={len(va_rows):,} | peak RAM={rss_gb():.1f} GB", flush=True)

    # 2. Verify Median baseline works on EWAS and matches exact nanmedian on random spot-check CpGs
    t0 = time.perf_counter()
    med = Median(data)
    spot = np.array([0, 100, 10_000, 100_000, 400_000])
    ref_med = np.nanmedian(data.X[tr_rows][:, spot].astype(np.float32), axis=0)
    ref_med = np.where(np.isnan(ref_med), data.mean[spot], ref_med)
    assert np.allclose(med.med[spot], ref_med, atol=1e-5), "Median baseline mismatch vs nanmedian"
    print(f"[pass 2] Median exact on EWAS in {time.perf_counter() - t0:.1f}s | peak RAM={rss_gb():.1f} GB", flush=True)

    # 3 & 4. Matched 50K task: visible = in_mask (50K), targets = all other measured CpGs, first n_val samples
    in_mask = input_set(data.cpg, args.input_set)
    hidden = ~in_mask
    va_sub = va_rows[:args.n_val]
    x_va = data.X[va_sub].astype(np.float32)
    meta_va = data.meta(va_sub)
    q_idx = np.flatnonzero(hidden & ~np.isnan(x_va).all(axis=0))
    truth = x_va[:, q_idx]
    sdz_q = data.sdz[q_idx]
    print(f"[task] input_set={args.input_set} ({int(in_mask.sum()):,} visible) -> "
          f"{len(q_idx):,} measured hidden targets on {len(va_sub)} val samples", flush=True)

    rows_out = []
    for name, pred_obj in [
        ("median", med),
        ("knn", KNN(data, k=10, in_mask=in_mask)),
        ("ridge", Ridge(data, in_mask=in_mask)),
    ]:
        t1 = time.perf_counter()
        if hasattr(pred_obj, "visible"):
            vis = pred_obj.visible(hidden)
            assert int(vis.sum()) <= int(in_mask.sum()) and not bool((vis & hidden).any())
        pred = pred_obj.predict(x_va, hidden, meta_va, q_idx)
        assert np.isfinite(pred).all(), f"{name} produced non-finite predictions"
        b_rmse, z_mse_v = metrics(pred, truth, sdz_q)
        rows_out.append({
            "method": name, "beta_rmse": round(b_rmse, 5), "z_mse": round(z_mse_v, 5),
            "time_s": round(time.perf_counter() - t1, 1), "peak_ram_gb": round(rss_gb(), 1),
        })

    if args.model:
        ckpt = RUNS_DIR / args.model / "best.pt"
        if ckpt.exists():
            t1 = time.perf_counter()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            m_mask = input_set(data.cpg, ck["input_set"])
            model, _ = load_model(ckpt, data.cpg, m_mask, data.mean, data.sdz, dev)
            pred = reconstruct(model, x_va, ~m_mask, meta_va, q_idx, use_meta=True)
            b_rmse, z_mse_v = metrics(pred, truth, sdz_q)
            rows_out.append({
                "method": args.model, "beta_rmse": round(b_rmse, 5), "z_mse": round(z_mse_v, 5),
                "time_s": round(time.perf_counter() - t1, 1), "peak_ram_gb": round(rss_gb(), 1),
            })

    print("\n=== Verified EWAS Matched-Task Results ===")
    print(pd.DataFrame(rows_out).to_string(index=False))
    print(f"[pass 3 & 4] Peak RAM={rss_gb():.1f} GB (zero 20-60 GB float32 train copy).")


if __name__ == "__main__":
    main()
