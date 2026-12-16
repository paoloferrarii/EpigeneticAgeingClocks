#!/usr/bin/env python3
"""Write every figure of the report in fig_result/, from the result files of the pipeline.

Each figure comes from a function of this folder (quality_control, training, clocks,
architecture), which can also be imported on its own, for instance from a notebook:

    from clocks import fig_clock_methods_100k
    fig_clock_methods_100k(Path("fig_result"))

A figure whose result files are missing is skipped with a message, and the others are still
written. The report reads figures/, so copy from fig_result/ once a figure is the one you want.

Usage (from this folder or from the repository root):
    python docs/report/fig_scripts/make_figures.py
    python docs/report/fig_scripts/make_figures.py --results-dir <dir> --panel variance_na20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architecture import fig_architecture  # noqa: E402
from clocks import fig_clock_methods, fig_clock_methods_100k  # noqa: E402
from data import EXPLORE_DIR, RESULTS_DIR, RUNS_DIR  # noqa: E402
from quality_control import fig_qc_before_after  # noqa: E402
from style import PANELS  # noqa: E402
from training import fig_training_curves  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "fig_result"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="the CSVs of evaluate.py and ridge_meta_regressions.py")
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="the runs of train.py")
    p.add_argument("--explore-dir", type=Path, default=EXPLORE_DIR,
                   help="folder of the sample_qc.tsv of explore_ewas.py")
    p.add_argument("--panel", default=PANELS[0], choices=PANELS,
                   help="panel shown in the clock figures")
    p.add_argument("--clock", default="horvath2013", help="clock shown in the clock figures")
    return p.parse_args()


def main():
    args = parse_args()
    written = [
        fig_qc_before_after(args.out_dir, args.explore_dir),
        fig_architecture(args.out_dir),
        fig_training_curves(args.out_dir, args.runs_dir),
        fig_clock_methods_100k(args.out_dir, args.results_dir, args.panel, args.clock),
        fig_clock_methods(args.out_dir, args.results_dir, args.panel, args.clock),
    ]
    done = [p for p in written if p is not None]
    print(f"\n{len(done)}/{len(written)} figures in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
