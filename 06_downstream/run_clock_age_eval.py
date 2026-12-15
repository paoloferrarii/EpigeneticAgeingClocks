#!/usr/bin/env python3
"""Run 05_imputation/evaluate.py but write CSVs under a writable out root.

Why: many folders in data/05_imputation/runs/<model>/ are owned by another user
(nobody), so evaluate.py dies with PermissionError on eval_ewas_test.csv.
This wrapper keeps checkpoints/loads the same, but writes to:

    data/05_imputation/runs/_clock_ages_summary/<method>/

Usage (same flags as evaluate.py, plus optional --out-root):

    python 06_downstream/run_clock_age_eval.py --method ridge --dataset ewas \
      --input-set tsv:data/feature_rankings_v2/cluster_hybrid_complete.tsv:50000 \
      --splits test --scenarios input_set

    python 06_downstream/run_clock_age_eval.py --method cluster_hybrid_complete_d32 \
      --dataset ewas --splits test --scenarios input_set
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMP = ROOT / "05_imputation"
DEFAULT_OUT_ROOT = ROOT / "data" / "05_imputation" / "runs" / "_clock_ages_summary"

# peel our flag before evaluate parses argv
out_root = DEFAULT_OUT_ROOT
argv = []
args = sys.argv[1:]
i = 0
while i < len(args):
    if args[i] == "--out-root" and i + 1 < len(args):
        out_root = Path(args[i + 1])
        i += 2
        continue
    argv.append(args[i])
    i += 1
sys.argv = [sys.argv[0], *argv]

sys.path.insert(0, str(IMP))
import evaluate  # noqa: E402

out_root = out_root.resolve()
out_root.mkdir(parents=True, exist_ok=True)

# evaluate.main() writes to RUNS_DIR/<name>/, but make_predictor also loads
# RUNS_DIR/<method>/<ckpt>.pt. Remap RUNS_DIR only for output; keep checkpoint
# loads on the real runs directory (evaluate.py itself is not writable here).
ckpt_runs_dir = evaluate.RUNS_DIR
_orig_make_predictor = evaluate.make_predictor


def make_predictor(args, data):
    saved = evaluate.RUNS_DIR
    evaluate.RUNS_DIR = ckpt_runs_dir
    try:
        return _orig_make_predictor(args, data)
    finally:
        evaluate.RUNS_DIR = saved


evaluate.make_predictor = make_predictor
evaluate.RUNS_DIR = out_root
print(f"[run_clock_age_eval] writing under {out_root}", flush=True)
print(f"[run_clock_age_eval] checkpoints from {ckpt_runs_dir}", flush=True)
evaluate.main()
