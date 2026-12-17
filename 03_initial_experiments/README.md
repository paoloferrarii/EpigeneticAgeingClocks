# Initial experiments on the clocks

Before the imputation we checked the pyaging clocks (Hannum, Horvath 2013) on public blood cohorts.
The results are in the appendix "Initial experiments" of the report.

| Experiment | Question | Cohort |
|---|---|---|
| coverage | how many CpGs of each clock are missing? | GSE40279, GSE42861 (450K), GSE157131 (EPIC) |
| accuracy | does the clock age follow the chronological age when none is missing? | GSE40279 |
| fills | what changes with the value put in place of the missing CpGs? | GSE157131 |

| File | Role |
|---|---|
| `initial_experiments.py` | one function per experiment; run as a script, it writes every table to `results/eval/` |
| `comparing_clocks.ipynb` | the same experiments with plots and comments |

Run on a compute node, after `scripts/data/01_geo.sbatch` and `scripts/data/02_clocks.sbatch`:

```bash
python 03_initial_experiments/initial_experiments.py
```

The three fills are the reference medians that pyaging ships (`pyaging_median`), the medians of
GSE40279 (`donor_median`) and zero. A CpG that the array does not measure is missing for every
sample, so imputing it from similar samples (the `knn` option of pyaging) is not possible: pyaging
uses its medians also in that case.
