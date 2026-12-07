# Week results pack (missing-CpG primary)

Plan: `docs/superpowers/plans/2026-12-07-missing-cpg-clock-validation.md`  
Code: `04_eval/run_eval.py` (single script) · Lit: `docs/eval/missing_cpg_lit_notes.md`

## 1. Gold / sanity (implementation check)

Command: `python 04_eval/run_eval.py gold --gse GSE40279 --clocks hannum horvath2013`

| Clock | Reference | n | MAE | r | bias |
|-------|-----------|---|-----|---|------|
| hannum | chronological age | 656 | 6.10 | 0.947 | +5.53 |
| horvath2013 | chronological age | 656 | 4.77 | 0.918 | −2.34 |

**Label:** chronological-age sanity on Hannum’s cohort (GSE40279), **not** author-calculator gold.  
To upgrade: put `results/eval/gold/GSE40279_<clock>_author.csv` (`ID,author_age`) and re-run `gold`.

## 2. Coverage (same features available?)

File: `results/eval/coverage_clock_gse.csv`

Highlights:

- 450K disease sets (GSE42861, GSE111629): core clocks mostly `ok` (0 missing).
- EPIC GSE157131: Hannum/Horvath `warn` (missing CpGs); still often predicted if policy ≠ `fail`.
- GSE40279 GrimAge2: `warn` (~7% missing) → `fail` refuses, other policies still score.

## 3. Missingness policies (primary finding)

File: `results/eval/policy_compare_summary.csv`

- **`fail` vs continue:** on GSE157131, Hannum/Horvath/GrimAge2 **refuse** under `fail` but return ages under knn/median/drop — silent continuation is exactly the lit problem.
- **knn = median = drop** on these matrices when scoring: **no cell-level NaNs left** after `standardize_cpg.py`. Cell-imputation debate must be run on raw/pre-impute betas later; feature-absence is the claim we can nail now.

## 4. Trust without author gold

We trust a prediction when: coverage `ok`/`warn`, policy named, and sanity on a reference GSE looks sane.  
We **do not claim** a clock×GSE when coverage is `do_not_claim` or when `fail` would refuse and we have no justification to continue.

## 5. Disease (secondary): RA on GSE42861

Command: `python 04_eval/run_eval.py disease --gse GSE42861 --clocks horvath2013 hannum dnamphenoage --policy knn`  
Model: AgeAccel ~ disease + age (disease: RA=1, control=0).

| Clock | n | beta_dis (AgeAccel) | policy |
|-------|---|---------------------|--------|
| dnamphenoage | 689 | +2.69 | knn |
| hannum | 689 | +0.35 | knn |
| horvath2013 | 689 | −1.35 | knn |

**Disclaimer:** cross-sectional association only — not GrimAge/PhenoAge mortality validation.

## 6. Non-claims

- No FHS/WHI mortality replication.
- No author-calculator gold until CSV deposited.
- No claim that knn≠median on current standardized pickles (NaNs already filled upstream).
