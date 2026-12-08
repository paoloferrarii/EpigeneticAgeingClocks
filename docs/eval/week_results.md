# Week results pack (missing CpG primary)

Walkthrough: `main.ipynb`  
Code: `04_eval/run_eval.py`, `04_eval/knn.py` · Lit: `docs/eval/missing_cpg_lit_notes.md`

## 1. Gold / sanity (implementation check)

Command: `python 04_eval/run_eval.py gold --gse GSE40279 --clocks hannum horvath2013`

| Clock | Reference | n | MAE | RMSE | r | bias | notes |
|-------|-----------|---|-----|------|---|------|-------|
| hannum | chronological age | 656 | **5.51** | **6.78** | 0.946 | **+4.75** | after including 2 `ch.*` (was MAE 6.10 / bias +5.53 on 69 cg only) |
| horvath2013 | chronological age | 656 | 4.77 | 6.33 | 0.918 | -2.34 | unchanged |

**Label:** chronological age sanity on Hannum’s cohort (GSE40279), **not** author calculator gold.  
Paper cited comparison also in `main.ipynb` Story B. Hannum 2013 Figure 2B labels primary-cohort RMSE as **3.88 y** (text rounds to 3.9); Horvath blood figure uses median |err|. **Plot those metrics in separate panels** - do not mix RMSE and median |err| on one axis.  
Hannum RMSE 6.78 vs paper 3.88 is an **expected gap under our setup** (pyaging CpG-only vs paper sex/BMI; chrono age not author calculator; same cohort => not independent validation), not a broken scorer.  
To upgrade: put shared `results/eval/gold/GSE40279_<clock>_author.csv` (`ID,author_age`) and re-run `gold`.

## 2. Coverage

File: shared `results/eval/coverage_clock_gse.csv` (default OUT under the SCITAS project).

- Hannum features: **71** probes (69 `cg*` + 2 `ch.*`); both `ch.*` are present on GSE40279 / GSE42861
- GSE40279 / GSE42861: hannum & horvath2013 **0% missing** (`ok`) after including `ch.*`
- EPIC GSE157131: hannum still `warn` (platform gaps among cg sites; recompute frac with n=71)

## 3. Incomplete fills + cell imputer bootstrap (primary finding)

Files: `incomplete_fill_summary.csv`, `bootstrap_imputer_grid_summary_GSE40279.csv` (prefer grid over a single mask CSV).

**Platform gaps (GSE157131):** all fills score 946 samples (unlike `fail`, which returns no age). Prefer **`N_BOOT=500`** bootstrap CIs on MAE / r and paired delta MAE vs packaged_median (see `main.ipynb` Story 3).

| Clock | packaged MAE | zero MAE | donor MAE |
|-------|--------------|----------|-----------|
| hannum | ~4.05 | **~14.9** | ~3.73 |
| horvath2013 | ~4.48 | ~5.63 | ~4.91 |

Zero fill wrecks Hannum. Packaged and donor stay usable; delta MAE CIs vs packaged typically exclude 0. Correlations barely change across fills (bias/MAE move).

**Cell imputers (GSE40279):** prefer the multi-run grid in `knn.py` (`--mask-fracs 0.05 0.10 0.20 --seeds 0 1 2 3 4`, `n_boot=500`). A single 5% / one-seed run is only a pilot; report mean delta MAE, spread, and fraction of runs whose delta MAE CI excludes 0. Untouched GEO matrices have 0 cell NaNs, so a mask is required for that contrast.

## 4. Trust without author gold

Trust a prediction when: coverage `ok` (or labeled incomplete fill), policy named, and reference sanity looks sane.  
Do not claim when coverage is `do_not_claim`.

## 5. Disease (secondary): RA on GSE42861

Command: `python 04_eval/run_eval.py disease --gse GSE42861 --clocks horvath2013 hannum dnamphenoage --policy knn`  
Model: AgeAccel ~ disease + age (RA=1, control=0).

| Clock | n | beta_dis (AgeAccel) | policy |
|-------|---|---------------------|--------|
| dnamphenoage | 689 | +2.69 | knn |
| hannum | 689 | +0.35 | knn |
| horvath2013 | 689 | −1.35 | knn |

**Exploratory** cross sectional association only: no cell-composition or smoking adjustment yet; not causal; not mortality validation. Prefer re-running under coverage `ok` + disclosed policy. Note: policy name `knn` on feature-absent EPIC still uses pyaging packaged medians for missing rows.

## 6. Non-claims

- No FHS/WHI mortality replication
- No author calculator gold until CSV deposited
- No claim that deposited GEO betas still have cell NaNs (they do not for the GSEs we checked)
- No causal or adjusted disease claim from the GSE42861 betas above
