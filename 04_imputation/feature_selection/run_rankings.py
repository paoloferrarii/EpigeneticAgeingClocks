#!/usr/bin/env python3
"""Rank the CpGs with the four methods of the report, on the train split and without using the
clocks. A panel is the first K CpGs of a ranking, K up to --depth.

Writes <out-dir>/<ranking>.tsv (cpg_id, score, rank), one row per CpG of the universe.

Usage (GPU node):
    python 04_imputation/feature_selection/run_rankings.py
    python 04_imputation/feature_selection/run_rankings.py --methods svd_qr cluster_hybrid_complete
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EWAS_BLOOD, RANKINGS_DIR, SEED  # noqa: E402
from feature_selection.clustering import rank_cluster_hybrid  # noqa: E402
from feature_selection.common import TrainData, write_ranking  # noqa: E402
from feature_selection.mutual_info import rank_mi_mrmr  # noqa: E402
from feature_selection.svd_qr import rank_svd_qr  # noqa: E402
from feature_selection.variance import rank_variance  # noqa: E402

METHODS = {"variance_na20": rank_variance, "mi_mrmr_diff_lam2.0": rank_mi_mrmr,
           "cluster_hybrid_complete": rank_cluster_hybrid, "svd_qr": rank_svd_qr}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--depth", type=int, default=100_000, help="size of the largest panel")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--out-dir", type=Path, default=RANKINGS_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    data = TrainData(args.data_dir)
    print(f"{len(data.X)} train samples, {len(data.candidates)} candidate CpGs, {data.device}",
          flush=True)
    for name in args.methods:
        t0 = time.time()
        order, score = METHODS[name](data, args.depth, args.seed)
        write_ranking(args.out_dir / f"{name}.tsv", data, order, score)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
