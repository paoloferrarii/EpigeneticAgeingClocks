#!/usr/bin/env python3
"""evaluate.py wrapper that writes under _clock_ages_summary/ (writable)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "06_downstream"))
from paths import CLOCK_AGES, DATA  # noqa: E402

os.environ.setdefault("EPICLOCK_DATA", str(DATA))
IMP = ROOT / "05_imputation"
out_root = CLOCK_AGES
argv, args, i = [], sys.argv[1:], 0
while i < len(args):
    if args[i] == "--out-root" and i + 1 < len(args):
        out_root = Path(args[i + 1]); i += 2; continue
    argv.append(args[i]); i += 1
sys.argv = [sys.argv[0], *argv]
sys.path.insert(0, str(IMP))
import evaluate  # noqa: E402

out_root = out_root.resolve(); out_root.mkdir(parents=True, exist_ok=True)
ckpt, _orig = evaluate.RUNS_DIR, evaluate.make_predictor


def make_predictor(args, data):
    saved = evaluate.RUNS_DIR
    evaluate.RUNS_DIR = ckpt
    try:
        return _orig(args, data)
    finally:
        evaluate.RUNS_DIR = saved


evaluate.make_predictor = make_predictor
evaluate.RUNS_DIR = out_root
print(f"[clock-age-eval] out={out_root} ckpt={ckpt}", flush=True)
evaluate.main()
