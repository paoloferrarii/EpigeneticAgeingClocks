#!/usr/bin/env python3
"""Orchestrator for the CpG feature selection study (Methods 1-4 + Phase A proxy evaluation).

Usage:
    python 05_imputation/feature_selection/run_all.py
    python 05_imputation/feature_selection/run_all.py --methods baselines,mi,clustering,svd_qr,eval
    python 05_imputation/feature_selection/run_all.py --skip-existing --top-k 50000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IMPUTATION_DIR = Path(__file__).resolve().parent.parent
if str(IMPUTATION_DIR) not in sys.path:
    sys.path.insert(0, str(IMPUTATION_DIR))

from config import EWAS_BLOOD  # noqa: E402
from feature_selection.baselines import run_mean_abs_r, run_mean_r2, run_variance  # noqa: E402
from feature_selection.clustering import run_cluster_genomic, run_cluster_hybrid  # noqa: E402
from feature_selection.common import (  # noqa: E402
    DEFAULT_MAX_NA,
    TimingLogger,
    get_device,
    load_ewas_train,
    seed_everything,
)
from feature_selection.eval_proxy import DEFAULT_KS, run_proxy_eval  # noqa: E402
from feature_selection.mutual_info import run_mi_mrmr, run_mi_relevance  # noqa: E402
from feature_selection.svd_qr import run_svd_methods  # noqa: E402

ALL_STAGES = ("baselines", "mi", "clustering", "svd_qr", "eval")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data-dir>/feature_rankings")
    p.add_argument("--methods", default="all", help=f"comma-separated subset of {ALL_STAGES} or 'all'")
    p.add_argument("--max-na", type=float, default=DEFAULT_MAX_NA)
    p.add_argument("--top-k", type=int, default=50_000, help="target cluster / QR selection count")
    p.add_argument("--mrmr-k", type=int, default=100_000, help="number of mRMR selection steps")
    p.add_argument("--svd-rank", type=int, default=1_000)
    p.add_argument("--n-mi-samples", type=int, default=5_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--cpu", action="store_true", help="force CPU execution")
    return p.parse_args()


def _load_rel_from_tsv(tsv_path: Path, cpg: pd.DataFrame) -> np.ndarray:
    df = pd.read_csv(tsv_path, sep="\t", usecols=["cpg_id", "score"]).set_index("cpg_id")["score"]
    return df.reindex(cpg["probe"]).to_numpy(np.float64)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    stages = set(ALL_STAGES) if args.methods == "all" else {s.strip() for s in args.methods.split(",") if s.strip()}
    unknown = stages - set(ALL_STAGES)
    if unknown:
        raise ValueError(f"unknown stages {sorted(unknown)}; expected subset of {ALL_STAGES}")

    out_dir = args.out_dir or (args.data_dir / "feature_rankings")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = get_device(prefer_gpu=not args.cpu)
    timings = TimingLogger(out_dir / "timings.tsv")
    svd_cache = out_dir / f"cache_svd_na{int(round(args.max_na * 100))}_r{args.svd_rank}.npz"
    print(f"[run_all] device={dev} | stages={sorted(stages)} | out={out_dir} | seed={args.seed}", flush=True)

    bundle = load_ewas_train(args.data_dir)

    def need(name: str) -> bool:
        return not (args.skip_existing and (out_dir / f"{name}.tsv").exists())

    if "baselines" in stages:
        if need("variance"):
            run_variance(bundle, out_dir, timings, max_na=None, name="variance")
        if need("variance_na20"):
            run_variance(bundle, out_dir, timings, max_na=args.max_na, name="variance_na20")
        if need("mean_r2"):
            run_mean_r2(bundle, out_dir, timings, dev, max_na=args.max_na)
        if need("mean_abs_r"):
            run_mean_abs_r(bundle, out_dir, timings, dev, max_na=args.max_na, seed=args.seed)

    if "mi" in stages:
        if need("mi_relevance"):
            _, rel_scores = run_mi_relevance(
                bundle, out_dir, timings, dev, max_na=args.max_na,
                n_mi_samples=args.n_mi_samples, seed=args.seed,
            )
        else:
            rel_scores = _load_rel_from_tsv(out_dir / "mi_relevance.tsv", bundle.cpg)
        if need("mi_mrmr"):
            run_mi_mrmr(
                bundle, rel_scores, out_dir, timings, dev, max_na=args.max_na,
                k_select=args.mrmr_k, n_mi_samples=args.n_mi_samples, seed=args.seed,
            )

    if "clustering" in stages:
        if need("cluster_hybrid"):
            run_cluster_hybrid(
                bundle, out_dir, timings, dev, svd_cache=svd_cache, max_na=args.max_na,
                svd_rank=args.svd_rank, target_k=args.top_k, seed=args.seed, n_workers=args.workers,
            )
        if need("cluster_genomic"):
            run_cluster_genomic(
                bundle, out_dir, timings, dev, max_na=args.max_na,
                target_k=args.top_k, n_workers=args.workers,
            )

    if "svd_qr" in stages:
        if need("svd_qr"):
            run_svd_methods(
                bundle, out_dir, timings, dev, svd_cache=svd_cache,
                max_na=args.max_na, svd_rank=args.svd_rank, k_select=args.top_k,
            )

    if "eval" in stages:
        eval_df, diag_df, _ = run_proxy_eval(bundle, out_dir, dev, ks=DEFAULT_KS, diag_k=args.top_k, seed=args.seed)
        top = eval_df[eval_df["k"] == min(args.top_k, int(eval_df["k"].max()))].sort_values("val_beta_rmse")
        print("\n=== Validation Kernel Ridge Summary (top-K) ===", flush=True)
        print(top.to_string(index=False), flush=True)
        print("\n=== Structural Diagnostics ===", flush=True)
        print(diag_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
