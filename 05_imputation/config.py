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
RANKINGS_DIR = WORK_DIR / "rankings"               # written by feature_selection/run_rankings.py
RUNS_DIR = WORK_DIR / "models"                     # written by train.py, one folder per run
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "imputation"   # evaluations, explore_ewas.py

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
# PANEL RANKINGS (feature_selection)
# --------------------------------------------------------------------------
# CpGs beyond these limits (on the train split) go to the bottom of every ranking
SD_THRESHOLD = 0.01       # minimum sd of beta
NA_THRESHOLD = 0.20       # maximum fraction of missing values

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
# MODELS (the runs of the report; every value can be overridden from train.py's command line)
# --------------------------------------------------------------------------
# model: arguments of the class; train: settings of the training loop, the same keys for both
MLP_CONFIG = dict(
    model=dict(
        hidden=[16],           # sizes of the hidden layers
        dropout=0.2,
        meta_drop=0.0,         # probability of hiding each metadata field
    ),
    train=dict(
        batch=256,
        epochs=200,            # maximum number of epochs
        patience=10,           # stop after this many epochs without a lower val z-MSE
        lr=1e-3,
        weight_decay=0.0,
        warmup=0,              # steps of linear warmup of the learning rate
        cosine=False,          # cosine decay to 0 over the epochs (False = constant)
        clip_grad=0.0,         # maximum norm of the gradient (0 = no clipping)
        amp=False,             # mixed precision on the GPU
    ),
)
TRANSFORMER_CONFIG = dict(
    model=dict(
        d=16,                  # token width
        heads=2,
        layers=3,              # encoder blocks, on the panel CpGs
        dec_layers=1,          # decoder blocks, on all the CpGs of the universe
        group_size=128,        # CpGs per local group
        ff_mult=2,
        dropout=0.1,
        meta_drop=0.3,
        grad_checkpoint=True,  # recompute the activations in the backward pass: less GPU memory
    ),
    train=dict(
        batch=4,
        epochs=12,             # about 30,000 steps on 10,075 samples
        patience=3,
        lr=1e-4,
        weight_decay=0.05,
        warmup=1_000,
        cosine=True,
        clip_grad=1.0,
        amp=True,
    ),
)
