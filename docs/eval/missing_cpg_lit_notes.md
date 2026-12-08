# Primary DS problem: silent / aggressive missing-CpG handling

## Claim

Applied epigenetic clock papers often report DNAmAge / AgeAccel **without stating** (i) what fraction of clock CpGs were absent from the array/matrix, or (ii) what was done about them. Same betas can yield a number or a refusal depending on policy, and readers cannot tell which.

## What we measured

Tools: `04_eval/run_eval.py`, `04_eval/knn.py` · walkthrough: `main.ipynb` · outputs: `results/eval/`.

1. **Coverage** (`coverage_clock_gse.csv`): clock CpGs absent as rows from each `methylation.pkl`.
2. **Trust:** ≤2% `ok`, ≤10% `warn`, else do not claim. Official ages only when `ok` (or a labeled incomplete run).
3. **Incomplete fills** (EPIC gaps): compare strategies that still return ages: `packaged_median`, `zero`, `donor_median`. Label them incomplete / non official. `fail` is a trust rule (no age), not an MAE baseline.
4. **Cell imputers:** GEO series matrices for GSE40279 / GSE42861 / GSE157131 have **0 cell NaNs** (Hannum KNN’d before deposit). knn vs median on cells needs a punch hole mask on a complete GSE (`knn.py`), not the untouched deposit.

### Evidence snapshot

| Setting | Result |
|---------|--------|
| GSE157131 hannum ~8.7% / horvath ~5.4% missing | `warn`; incomplete fills score n=946 |
| Zero fill on GSE157131 hannum | MAE ~14 y (bias dominates); r barely moves |
| Packaged vs donor median | Both sane; small MAE deltas (donor a bit better for Hannum) |
| GSE40279 multi-run cell mask grid | Prefer seeds × mask fracs; do not overclaim from one 5% seed |
| GSE40279 / GSE42861 hannum & horvath | 0% feature missing (`ok`); Hannum n_cpgs=71 incl. ch.* |

## What we recommend

1. Always publish clock × dataset **frac_missing** and trust label.
2. Default: **`fail` or an explicit labeled fill**, never undocumented median.
3. Do not treat deposited GEO betas as if they still have cell NaNs when they do not.
4. Without author gold ages: trust = coverage + disclosed policy + chronological sanity on a reference GSE.

## Aside

Hannum metrics on **GSE40279** are same cohort / non independent. Pipeline check only.
