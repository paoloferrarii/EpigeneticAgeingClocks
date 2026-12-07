# Week results pack (missing CpG primary)

Walkthrough: `main.ipynb`  
Code: `04_eval/run_eval.py`, `04_eval/knn.py` · Lit: `docs/eval/missing_cpg_lit_notes.md`

## 1. Gold / sanity (implementation check)

Command: `python 04_eval/run_eval.py gold --gse GSE40279 --clocks hannum horvath2013`

| Clock | Reference | n | MAE | r | bias |
|-------|-----------|---|-----|---|------|
| hannum | chronological age | 656 | 6.10 | 0.947 | +5.53 |
| horvath2013 | chronological age | 656 | 4.77 | 0.918 | −2.34 |

**Label:** chronological age sanity on Hannum’s cohort (GSE40279), **not** author calculator gold.  
Paper cited comparison also in `main.ipynb` Story B (preprocessing gaps expected).  
To upgrade: put `results/eval/gold/GSE40279_<clock>_author.csv` (`ID,author_age`) and re-run `gold`.

## 2. Coverage

File: `results/eval/coverage_clock_gse.csv`

- GSE40279 / GSE42861: hannum & horvath2013 **0% missing** (`ok`)
- EPIC GSE157131: hannum ~8.7%, horvath2013 ~5.4% (`warn`)

## 3. Incomplete fills + cell imputer bootstrap (primary finding)

Files: `incomplete_fill_summary.csv`, `bootstrap_imputer_GSE40279_mask0.05.csv`

**Platform gaps (GSE157131):** all fills score 946 samples (unlike `fail`, which returns no age).

| Clock | packaged MAE | zero MAE | donor MAE |
|-------|--------------|----------|-----------|
| hannum | ~3.83 | **~14.5** | ~3.55 |
| horvath2013 | ~4.48 | ~5.63 | ~4.91 |

Zero fill wrecks Hannum. Packaged and donor stay usable; correlations barely change across fills (bias/MAE move).

**Cell imputers (GSE40279, 5% random mask):** knn slightly better than median (ΔMAE ~−0.07 to −0.12 y; CI below 0). Untouched GEO matrices have 0 cell NaNs, so this mask is required for that contrast.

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

Cross sectional association only. Prefer re-running under coverage `ok` + disclosed policy.

## 6. Non-claims

- No FHS/WHI mortality replication
- No author calculator gold until CSV deposited
- No claim that deposited GEO betas still have cell NaNs (they do not for the GSEs we checked)
