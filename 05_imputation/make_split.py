#!/usr/bin/env python3
"""Clean the metadata of the EWAS blood samples (build_ewas.py) and split them.

Input:  EWAS_BLOOD/samples.tsv (row i = row i of beta.npy)
Output: EWAS_BLOOD/split.tsv   one row per kept sample:
            row          row of beta.npy
            sample_id, project_id, split (train / val / test), na_frac
            age          years (NaN = unknown)
            sex          SEX values of config, empty = unknown
            smoking      SMOKING values of config, empty = unknown
            disease      "control", one of the diseases with >= DISEASE_MIN samples, or "other disease"
            tissue       tissue group (TISSUE_GROUP)
            tissue_raw, disease_raw   values as in EWAS Data Hub
            corr_mean    Pearson correlation with the mean profile (see Filters)
        EWAS_BLOOD/split_info.json   category lists (code = position + 1, 0 = unknown/masked),
                                     counts, settings

Filters: na_frac <= EWAS_NA_MAX, tissue not in DROP_TISSUES, then correlation with the mean
profile >= EWAS_CORR_MIN. The mean profile is the per-CpG mean over the samples kept by the first
two filters; the correlation of a sample is computed on its measured CpGs. It removes broken data
(inverted betas, betas assigned to the wrong CpGs), not biologically extreme samples.
Split: random inside each GSE (project_id), EWAS_VAL_FRAC / EWAS_TEST_FRAC of its samples
(rounded, so GSEs with very few samples end up entirely in train), seed SEED.
The disease list is computed on all kept samples (disease is an input, not a target).

Usage:
    python 05_imputation/make_split.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_ewas import load_ewas  # noqa: E402
from config import (DISEASE_MIN, EWAS_BLOOD, EWAS_CORR_MIN, EWAS_NA_MAX,  # noqa: E402
                    EWAS_TEST_FRAC, EWAS_VAL_FRAC, SEED, SEX, SMOKING)

BLOCK = 512    # sample rows of beta.npy read at a time

SEX_MAP = {"F": "female", "M": "male", "m": "male"}
SMOKING_MAP = {
    "non-smoker": "never",
    "former smoker": "former",
    "current smoker": "current",
    "occasional smoker": "occasional",
    "ever smoker": "ever",
    "smoker": "ever",               # current vs former not given
}
DISEASE_MERGE = {                   # spelling variants and merged categories
    "Ulcerative colitis": "ulcerative colitis",
    "crohn's disease": "Crohn's disease",
    "frontotemporal dementia; motor neurone disease": "frontotemporal dementia",
    "childhood asthma": "asthma",
}
DROP_TISSUES = ["B-lymphocyte cell line"]
TISSUE_GROUP = {
    "whole blood": "whole blood",
    "leukocyte": "leukocyte",
    "peripheral blood mononuclear cell": "pbmc",
    "lymphocyte enriched PBMC": "pbmc",
    "lymphocyte": "lymphocyte",
    "cord blood": "cord blood",
    "cord blood - leucocyte": "cord blood",
    "CD14+ monocyte": "monocyte",
    "CD4+ T cell": "cd4 t cell",
    "naive CD4+ T cell": "cd4 t cell",
    "resting naive CD4+ T cell": "cd4 t cell",
    "CD3+ CD4+ CD28- T cell": "cd4 t cell",
    "CD8+ T cell": "cd8 t cell",
    "CD3+ CD8+ CD27- T cell": "cd8 t cell",
    "T cell": "t cell other",
    "CD3+ T cell": "t cell other",
    "CD45RO-RA+ naive T cell": "t cell other",
    "CD45RO+RA- memory T cell": "t cell other",
    "CD25+ CD127- regulatory T cell": "t cell other",
    "cord blood - T cell": "t cell other",
    "CD19+ B cell": "b cell",
    "neutrophil": "granulocyte",
    "CD16+ neutrophil": "granulocyte",
    "granulocyte": "granulocyte",
    "cord blood - CD34+ cell": "other",
    "CD34+ enriched mobilized peripheral blood": "other",
    "menstrual blood": "other",
}
TISSUES = ["whole blood", "leukocyte", "pbmc", "lymphocyte", "cord blood", "monocyte",
           "cd4 t cell", "cd8 t cell", "t cell other", "b cell", "granulocyte", "other"]


def check_mapped(raw: pd.Series, mapping: dict, name: str):
    unknown = sorted(set(raw.dropna()) - set(mapping))
    if unknown:
        raise ValueError(f"{name}: values without a mapping: {unknown}")


def corr_with_mean(beta: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Pearson correlation of each sample (beta rows, increasing) with the per-CpG mean profile
    over the same samples, on the CpGs measured in that sample."""
    s, n = np.zeros(beta.shape[1]), np.zeros(beta.shape[1])
    for a in range(0, len(rows), BLOCK):
        x = np.asarray(beta[rows[a:a + BLOCK]], dtype=np.float32)
        ok = ~np.isnan(x)
        s += np.where(ok, x, 0.0).sum(0)
        n += ok.sum(0)
        print(f"  mean profile: {min(a + BLOCK, len(rows))}/{len(rows)}", flush=True)
    mu = (s / np.maximum(n, 1)).astype(np.float32)
    corr = np.empty(len(rows))
    for a in range(0, len(rows), BLOCK):
        x = np.asarray(beta[rows[a:a + BLOCK]], dtype=np.float32)
        ok = ~np.isnan(x)
        cnt = ok.sum(1)
        dx = np.where(ok, x - (np.where(ok, x, 0.0).sum(1) / cnt)[:, None], 0.0)
        dm = np.where(ok, mu - (np.where(ok, mu, 0.0).sum(1) / cnt)[:, None], 0.0)
        corr[a:a + BLOCK] = (dx * dm).sum(1) / np.sqrt((dx ** 2).sum(1) * (dm ** 2).sum(1))
        print(f"  correlation: {min(a + BLOCK, len(rows))}/{len(rows)}", flush=True)
    return corr


def split_labels(meta: pd.DataFrame) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    labels = np.empty(len(meta), dtype=object)
    for _, idx in meta.groupby("project_id", sort=True).indices.items():
        idx = rng.permutation(idx)
        n_test = int(round(EWAS_TEST_FRAC * len(idx)))
        n_val = int(round(EWAS_VAL_FRAC * len(idx)))
        labels[idx[:n_test]] = "test"
        labels[idx[n_test:n_test + n_val]] = "val"
        labels[idx[n_test + n_val:]] = "train"
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=EWAS_BLOOD,
                   help="directory for split.tsv and split_info.json (default: EWAS_BLOOD)")
    out_dir = p.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(EWAS_BLOOD / "samples.tsv", sep="\t", low_memory=False)
    m.insert(0, "row", np.arange(len(m)))
    n0 = len(m)

    drop_na = m["na_frac"] > EWAS_NA_MAX
    drop_tissue = m["tissue"].isin(DROP_TISSUES)
    m = m[~drop_na & ~drop_tissue].reset_index(drop=True)
    print(f"{n0} samples; dropped {int(drop_na.sum())} with na_frac > {EWAS_NA_MAX}, "
          f"{int((drop_tissue & ~drop_na).sum())} of tissues {DROP_TISSUES}; kept {len(m)}")

    print("correlation with the mean profile ...", flush=True)
    ewas, _ = load_ewas(EWAS_BLOOD)
    m["corr_mean"] = corr_with_mean(ewas.beta, m["row"].to_numpy())
    drop_corr = m["corr_mean"] < EWAS_CORR_MIN
    print(f"dropped {int(drop_corr.sum())} with correlation < {EWAS_CORR_MIN}, by GSE:")
    print(m[drop_corr].groupby("project_id")["corr_mean"].agg(["size", "min", "max"]).to_string())
    m = m[~drop_corr].reset_index(drop=True)
    print(f"kept {len(m)}; lowest remaining correlation {m['corr_mean'].min():.3f}")

    check_mapped(m["sex"], SEX_MAP, "sex")
    check_mapped(m["smoking"], SMOKING_MAP, "smoking")
    check_mapped(m["tissue"], TISSUE_GROUP, "tissue")
    assert set(SEX_MAP.values()) <= set(SEX) and set(SMOKING_MAP.values()) <= set(SMOKING)
    assert set(TISSUE_GROUP.values()) == set(TISSUES)

    out = m[["row", "sample_id", "project_id"]].copy()
    out["split"] = split_labels(m)
    out["na_frac"] = m["na_frac"]
    out["age"] = pd.to_numeric(m["age"], errors="coerce")
    out["sex"] = m["sex"].map(SEX_MAP)
    out["smoking"] = m["smoking"].map(SMOKING_MAP)

    disease = m["disease"].replace(DISEASE_MERGE).fillna("control")
    counts = disease[disease != "control"].value_counts()
    diseases = sorted(counts[counts >= DISEASE_MIN].index)
    out["disease"] = disease.where(disease.isin(diseases + ["control"]), "other disease")
    out["tissue"] = m["tissue"].map(TISSUE_GROUP)
    out["tissue_raw"] = m["tissue"]
    out["disease_raw"] = m["disease"]
    out["corr_mean"] = m["corr_mean"]
    out.to_csv(out_dir / "split.tsv", sep="\t", index=False)

    info = dict(
        sex=SEX, smoking=SMOKING, disease=["control", *diseases, "other disease"], tissue=TISSUES,
        counts=dict(split=out["split"].value_counts().to_dict(),
                    disease=out["disease"].value_counts().to_dict(),
                    tissue=out["tissue"].value_counts().to_dict()),
        settings=dict(na_max=EWAS_NA_MAX, disease_min=DISEASE_MIN, val_frac=EWAS_VAL_FRAC,
                      test_frac=EWAS_TEST_FRAC, seed=SEED, drop_tissues=DROP_TISSUES,
                      corr_min=EWAS_CORR_MIN),
    )
    (out_dir / "split_info.json").write_text(json.dumps(info, indent=2))

    print("\nsplit:"); print(out["split"].value_counts().to_string())
    print("\ndisease x split:"); print(pd.crosstab(out["disease"], out["split"]).to_string())
    print("\ntissue x split:"); print(pd.crosstab(out["tissue"], out["split"]).to_string())
    print("\nknown: age", int(out["age"].notna().sum()), "| sex", int(out["sex"].notna().sum()),
          "| smoking", int(out["smoking"].notna().sum()))
    print(f"\nwritten {out_dir / 'split.tsv'} and split_info.json")


if __name__ == "__main__":
    main()
