# GEO cohorts

Public blood methylation cohorts from GEO, used by the [initial experiments](../03_initial_experiments/README.md).
`scripts/data/01_geo.sbatch` runs the three scripts in this order:

| File | Role |
|---|---|
| `config.py` | data folders and list of the cohorts |
| `geo_data_download_raw.py` | downloads the matrices -> `data/01_raw/<GSE>/` |
| `standardize_cpg.py` | betas, CpGs and samples with at least 90% of the values, median for the rest -> `data/02_standardized/<GSE>/methylation.pkl` |
| `standardize_meta.py` | same metadata columns for every cohort -> `std_meta.csv`, `meta_raw.csv` |
| `std_meta_choices.json` | the decisions behind `std_meta.csv` |

## Standardized metadata

`01_data_download/standardize_meta.py` writes, for each GSE, next to `methylation.pkl` in `data/02_standardized/<GSE>/`:

- `std_meta.csv`: one row per sample, same columns for every dataset: `ID, age, sex, disease, smoking, ethnicity, tissue, sbp, dbp` (age in years, blood pressure in mmHg, empty = missing). Join it to the CpG matrix on `ID` (the GSM accession, i.e. the CpG column names).
- `meta_raw.csv`: all raw GEO columns (treatments, batch, ...), for anything not standardized.

The decisions behind it (which raw column holds each attribute, how its values are mapped, with a `note` when not obvious) are in `std_meta_choices.json`.

Regenerate (compute node, shared folder, after `git pull --ff-only`):

```bash
python 01_data_download/standardize_meta.py # all GSE
python 01_data_download/standardize_meta.py GSE42861 # one GSE
```

To change a decision:

1. In your own clone, on an up-to-date `main`, create a branch.
2. Edit the dataset's entry in `std_meta_choices.json` and update its `note`, or redo it interactively: `python 01_data_download/standardize_meta.py <GSE> --ask --out-dir ~/test`.
3. Check it: `python 01_data_download/standardize_meta.py <GSE> --out-dir ~/test` must end without `ERRORS`.
4. Commit and bring the change into `main`.
5. In the shared folder: `git pull --ff-only`, rerun the script for that GSE and tell the team (analyses that used the old `std_meta.csv` must be rerun).

Never edit `std_meta_choices.json` or the CSV files by hand in the shared folder. For a new dataset, run `python 01_data_download/standardize_meta.py <GSE> --out-dir ~/test`: it is not in the JSON yet, so the script asks the questions and saves the answers there; then add it to `GSE_LIST` in `config.py`.
