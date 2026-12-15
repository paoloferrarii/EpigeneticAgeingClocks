"""Settings shared by the CpG imputation scripts (paths, split, model, training)."""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# PATHS
# --------------------------------------------------------------------------
DATA = Path(os.environ.get(
    "EPICLOCK_DATA", "/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data"))
CLOCK_FEATURES = DATA / "clocks" / "clock_features.csv"
ANNOT_DIR = DATA / "annotation"                    # written by download_annotation.py
ANNOT_TABLE = ANNOT_DIR / "cpg_annotation.tsv.gz"
EWAS_DIR = DATA / "ewas_datahub"                  # written by download_ewas.py (zip bundles)
WORK_DIR = DATA / "05_imputation"                  # EWAS data and runs of the imputation
EWAS_BLOOD = WORK_DIR / "ewas_blood"               # written by build_ewas.py (beta.npy, samples.tsv)
RUNS_DIR = WORK_DIR / "runs"                       # one folder per training run / baseline

# --------------------------------------------------------------------------
# SPLIT
# --------------------------------------------------------------------------
# EWAS Data Hub blood samples (make_split.py): random split inside each GSE (project_id)
EWAS_VAL_FRAC = 0.1
EWAS_TEST_FRAC = 0.1
EWAS_NA_MAX = 0.30        # samples with a larger fraction of NA over the universe are dropped
EWAS_CORR_MIN = 0.5       # samples whose correlation with the mean profile is lower are dropped
                          # (broken data: GSE105420 inverted at -0.99, GSE79237 at ~0; the rest >= 0.77)
DISEASE_MIN = 50          # diseases with fewer samples (all kept samples) -> "other disease"

SEED = 0

# --------------------------------------------------------------------------
# CPG UNIVERSE AND INPUT SETS
# --------------------------------------------------------------------------
# The model always outputs every CpG of the universe (450K probes with a hg19 position).
# The input set is configurable: the CpGs whose values the model receives.
SD_THRESHOLD = 0.01            # prefilter: train-set standard deviation of beta below this
INPUT_SETS = {
    "all": None,               # every CpG of the universe
    "pf": "prefilter",         # drop low-variance (sd < SD_THRESHOLD) and masked probes
    "top300k": 300_000,        # prefilter, then the most variable 300K
    "top150k": 150_000,
    "top50k": 50_000,
}

# --------------------------------------------------------------------------
# METADATA (codes: 0 = unknown / masked)
# --------------------------------------------------------------------------
SEX = ["male", "female"]
SMOKING = ["never", "former", "current", "occasional", "ever"]
AGE_SCALE = 100.0

# --------------------------------------------------------------------------
# EVALUATION
# --------------------------------------------------------------------------
CLOCKS = ["horvath2013", "hannum", "dnamphenoage"]

# --------------------------------------------------------------------------
# MODEL AND TRAINING DEFAULTS (overridable from train.py's command line)
# --------------------------------------------------------------------------
MODEL = dict(
    d=64,              # token width
    heads=4,
    layers=3,          # encoder blocks (local + global), on the visible CpGs
    dec_layers=1,      # decoder blocks (same block as the encoder, on all universe CpGs)
    group_size=128,    # input CpGs per local group
    ff_mult=2,
    dropout=0.1,
)
TRAIN = dict(
    batch=4,
    steps=30_000,
    lr=3e-4,
    weight_decay=0.05,
    warmup=1_000,
    meta_drop=0.3,         # probability of hiding each metadata field
    eval_every=1_000,
    ckpt_every=1_000,
)
# Training masks (defaults of train.py --p-epic --p-27k --frac-min --frac-max):
# probability of the EPIC gap, of the 27K gap, otherwise a random fraction in [frac_min, frac_max].
# One mask per batch, shared by its samples.
TRAIN_MASKS = dict(p_epic=0.2, p_27k=0.1, frac_min=0.05, frac_max=0.7)
