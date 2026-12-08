# This week (Barry)

Not mortality. Not FHS. Three jobs, then disease if time.

Interactive walkthrough: `main.ipynb` · code: `04_eval/run_eval.py`, `04_eval/knn.py`

## A. Show our clocks match the authors

- Start with `horvath2013` and `hannum` on **GSE40279**
- Ideal gold: **our age vs author calculator age** (CSV in `results/eval/gold/`). Until then: chronological age sanity + paper cited r / error
- GSE40279 **is** Hannum’s cohort → pipeline check, not independent validation for Hannum
- Gaps vs papers are expected if preprocessing differs (Horvath gold standard BMIQ; Hannum sex/BMI + detection p + KNN before GEO deposit)
- Only after that looks sane: same clocks on other GSEs

## B. Missing CpGs — explicit policy

Important data fact: for GSE40279 / GSE42861 / GSE157131 the **GEO series matrices already have 0 cell NaNs** (Hannum imputed with KNN before deposit). Upstream median in `standardize_cpg.py` does not change cells there.

What actually goes missing is **clock CpGs absent as rows** (EPIC vs 450K clocks).

For each clock × GSE:

- Report `%` missing and trust: ≤2% `ok`, ≤10% `warn`, else do not claim
- `ok` → official ages allowed
- `warn` / gaps → either `fail` (no age) or an **explicit incomplete fill**, labeled non official
- Compare fills that return ages: `packaged_median`, `zero`, `donor_median` (`04_eval/knn.py`)
- Optional cell imputer stress test: punch holes on complete GSE40279, knn vs median + bootstrap

No silent global median as the scientific default. Say what you filled.

## C. Paper angle

Primary: **missing CpG / fill handling**. Same incomplete clock, different fills → different MAE / bias (zero fill wrecks Hannum on GSE157131; packaged vs donor stay closer).

Optional second: **leakage** (Hannum “looks great” on GSE40279; held out sets will look worse).

## D. Disease — only after A–C

One dataset (e.g. **GSE42861** RA, or **GSE111629** Parkinson’s).  
AgeAccel ~ disease, control for age (± sex, smoking). **Exploratory association only** under a checked pipeline: no cell-composition or smoking adjustment yet, not causal, and **not** mortality validation.

## Done when

- [x] Coverage table clock × GSE (`results/eval/coverage_clock_gse.csv`)
- [x] Hannum / Horvath sanity on GSE40279 vs chronological age (+ paper cited metrics in `main.ipynb`)
- [ ] Author calculator gold overlay (optional upgrade)
- [x] Written missing data rule: platform gaps → `fail` or labeled fill; cell knn vs median via mask when needed
- [x] Short evidence: incomplete fills + punch hole bootstrap (`04_eval/knn.py`, notebook Story 3)
- [ ] Same clocks on more independent GSEs head to head
- [ ] (optional) one disease analysis under trusted coverage

Mortality = later. Not this week.
