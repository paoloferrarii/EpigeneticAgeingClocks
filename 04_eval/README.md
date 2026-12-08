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
└── results/eval/               # coverage / preds / summaries CSVs (default OUT)
```

Standardized GSEs currently present:  
`GSE27097`, `GSE40279`, `GSE41037`, `GSE42861`, `GSE84727`, `GSE111629`, `GSE157131`, `GSE197674`.

## Run (compute node, not login)

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
# or: cd /path/to/your/clone of EpigeneticAgeingClocks
conda activate MLproject1
export HF_HUB_CACHE=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data/clocks
export HF_HUB_OFFLINE=1

python 04_eval/run_eval.py coverage
python 04_eval/run_eval.py gold --gse GSE40279 --clocks hannum horvath2013
python 04_eval/run_eval.py policies --gse GSE40279 GSE42861 GSE157131
python 04_eval/run_eval.py disease --gse GSE42861
```

`run_eval.py` hardcodes `DATA` and default `OUT` to the shared project paths above  
(`/work/scitas-share/.../data` and `.../results/eval`). Create `OUT` if needed; do not rely on a home clone for shared results.

Coverage and predict use **all** probes listed in `clock_features.csv` for each clock (`cg*` and Illumina `ch.*`). Hannum is **71** features (69 `cg*` + 2 `ch.*`). Age / sex stay pyaging metadata, not probe features.

## Trust and policies

- **Trust** (frac of clock CpGs absent from the matrix): ≤2% `ok` · ≤10% `warn` · else `do_not_claim`
- **Policies:** `fail` · `drop_samples` · `knn` · `median_baseline` (critique only)

**Policy name caveat:** `run_eval` policy `knn` means pyaging’s cell imputer strategy among **present** features. When clock probes are absent as rows (EPIC gaps), those sites are still filled from **pyaging packaged medians**, not by knn across samples. For labeled incomplete feature fills, use `knn.py` (`packaged_median` / `zero` / `donor_median`).

### What the data support

Checked on SCITAS for GSE40279, GSE42861, GSE157131: RAW GEO series matrices and `02_standardized` pickles both have **0 cell NaNs** (Hannum deposited GSE40279 after KNN fill).

The evaluation claim on these matrices is therefore about **clock CpGs missing as rows**: `fail` (no age) or labeled incomplete fills (`packaged_median` / `zero` / `donor_median`), not about filling empty beta cells. Punch holes on a complete GSE in `knn.py` to stress test knn vs median as cell imputers.

Notes: `docs/eval/week_results.md`, `docs/eval/missing_cpg_lit_notes.md`.

## Incomplete fills + cell imputer bootstrap (`knn.py`)

```bash
# Incomplete EPIC fills + multi-run cell imputer grid (default: 5 seeds × 3 mask fracs)
python 04_eval/knn.py --gse GSE157131 --clocks hannum horvath2013 \
  --complete-gse GSE40279 --donor-gse GSE40279 \
  --mask-fracs 0.05 0.10 0.20 --seeds 0 1 2 3 4 --n-boot 200

# Legacy single mask / single seed
python 04_eval/knn.py --skip-incomplete --mask-frac 0.05 --seed 0 --n-boot 500 \
  --clocks hannum horvath2013
```

- **Platform gaps (EPIC `warn`):** compare fills that still return ages: `packaged_median`, `zero`, `donor_median` (incomplete, not official). Bootstrap MAE/r and Δ vs packaged.
- **Cell imputers:** on complete GSE40279, mask each of `--mask-fracs` of clock cells under each `--seeds`, knn vs median, sample bootstrap CIs per cell; grid summary reports mean ΔMAE, spread, and fraction of runs whose ΔMAE CI excludes 0.
