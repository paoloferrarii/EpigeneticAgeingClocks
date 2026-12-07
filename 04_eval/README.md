# Clock eval (missing CpG and policy focus)

**All data lives on SCITAS** (not in this git tree):

```text
/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/
├── data/
│   ├── 01_raw/                 # GEO series matrices
│   ├── 02_processed/           # intermediate processing
│   ├── 02_standardized/        # ← use this for eval
│   │   └── <GSE>/
│   │       ├── methylation.pkl # {"CpG": CpG×sample betas, "meta": ...}
│   │       ├── std_meta.csv    # ID, age, sex, disease, smoking, ...
│   │       └── meta_raw.csv
│   ├── 03_final/
│   ├── clocks/                 # pyaging HF cache + clock_features.csv
│   │   └── clock_features.csv
│   └── selection/              # selection_cache.json, selected_gse.txt
├── 04_eval/                    # this code (also synced here)
└── results/eval/               # coverage / preds / summaries CSVs
```

Standardized GSEs currently present:  
`GSE27097`, `GSE40279`, `GSE41037`, `GSE42861`, `GSE84727`, `GSE111629`, `GSE157131`, `GSE197674`.

## Run (compute node, not login)

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
conda activate MLproject1
export HF_HUB_CACHE=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data/clocks
unset HF_HUB_OFFLINE

python 04_eval/run_eval.py coverage
python 04_eval/run_eval.py gold --gse GSE40279 --clocks hannum horvath2013
python 04_eval/run_eval.py policies --gse GSE40279 GSE42861 GSE157131
python 04_eval/run_eval.py disease --gse GSE42861
```

`run_eval.py` hardcodes `DATA` to that `data/` folder. Outputs go to `results/eval/` under the repo you launch from (prefer the shared project path above).

## Trust and policies

- **Trust** (frac of clock CpGs absent from the matrix): ≤2% `ok` · ≤10% `warn` · else `do_not_claim`
- **Policies:** `fail` · `drop_samples` · `knn` · `median_baseline` (critique only)

### What the data support

Checked on SCITAS for GSE40279, GSE42861, GSE157131: RAW GEO series matrices and `02_standardized` pickles both have **0 cell NaNs** (Hannum deposited GSE40279 after KNN fill).

The evaluation claim on these matrices is therefore about **clock CpGs missing as rows**: `fail` (no age) or labeled incomplete fills (`packaged_median` / `zero` / `donor_median`), not about filling empty beta cells. Punch holes on a complete GSE in `knn.py` to stress test knn vs median as cell imputers.

Notes: `docs/eval/week_results.md`, `docs/eval/missing_cpg_lit_notes.md`.

## Incomplete fills + cell imputer bootstrap (`knn.py`)

```bash
python 04_eval/knn.py --gse GSE157131 --clocks hannum horvath2013 \
  --complete-gse GSE40279 --donor-gse GSE40279 --mask-frac 0.05 --n-boot 500
```

- **Platform gaps (EPIC `warn`):** compare fills that still return ages: `packaged_median`, `zero`, `donor_median` (incomplete, not official). Bootstrap MAE/r and Δ vs packaged.
- **Cell imputers:** on complete GSE40279, mask `mask-frac` of clock cells, knn vs median, bootstrap CIs.
