# Primary DS problem: silent / aggressive missing-CpG handling

## Claim

Applied epigenetic-clock papers often report DNAmAge / AgeAccel **without stating** (i) what fraction of clock CpGs were absent from the array/matrix, or (ii) what was done about them (drop sample, impute, use software defaults). That is a systematic reporting and validity problem: **the same betas can yield a number or a refusal depending on policy**, and readers cannot tell which.

## What we measured (this repo)

Tool: `04_eval/run_eval.py` · outputs under `results/eval/`.

1. **Coverage** (`coverage_clock_gse.csv`): for each clock × GSE, count CpGs in `clock_features.csv` missing from `methylation.pkl`.
2. **Policies:** `fail` (refuse if any clock CpG absent) vs `drop_samples` / `knn` / `median_baseline` (still predict on available CpGs).
3. **Important data fact:** current `02_standardized` matrices have **0 cell-level NaNs** (upstream median imputation in `standardize_cpg.py`). So knn vs median vs drop **agree** when all required CpGs are present. The actionable contrast is **platform / feature absence**, not residual NaNs.

### Evidence snapshot

| GSE | Clock | frac CpGs missing | `fail` | Other policies |
|-----|-------|-------------------|--------|----------------|
| GSE157131 (EPIC) | hannum | ~8.7% | **refuses** | MAE vs age ≈ 3.83 (n=946) |
| GSE157131 | horvath2013 | ~5.4% | **refuses** | MAE vs age ≈ 4.48 |
| GSE157131 | grimage2 | ~1.1% | **refuses** | still predicts |
| GSE40279 (450K) | hannum / horvath2013 | 0% | predicts | same numbers across policies |
| GSE40279 | grimage2 | ~7.0% (`warn`) | **refuses** | still predicts (MAE vs age ≈ 11.8) |

So: without a `fail` rule and a coverage table, a pipeline **silently** returns ages on incomplete feature sets (EPIC gaps, GrimAge2 gaps). That matches the “silent handling” critique.

## What we recommend

1. Always publish clock × dataset **frac_missing** (and trust: ≤2% ok, ≤10% warn, else do not claim).
2. Default scientific policy: **`fail` or explicit author-approved imputation**, never undocumented median.
3. Treat current team median fill in `standardize_cpg.py` as **legacy preprocessing**; eval path must not pretend cell NaNs still exist.
4. When no author gold predictions: trust = (coverage ok/warn) + (sanity vs chronological age on a reference GSE) + (policy disclosed).

## Optional second issue (aside, not primary)

Hannum metrics on **GSE40279** are same-cohort / non-independent (Hannum 2013 source data). Use them for implementation sanity, not as external validation.
