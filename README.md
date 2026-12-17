# From a sparse CpG panel to a dense methylome

Project 2 of CS-433 Machine Learning (ML4Science), EPFL, with the Fellay Lab (host: Barry Ryan).

Epigenetic clocks predict age from DNA methylation, but they need CpGs that small panels do not
measure. We reconstruct the 485,505 CpGs of the 450K array from a panel of 25,000, 50,000 or
100,000 of them plus the metadata of the sample, and check what the reconstruction does to the
age given by three clocks (Horvath, Hannum, PhenoAge).

Four methods (Meta, Ridge, an MLP and a light transformer) are compared on panels chosen by four
rankings. The report is [docs/report/report.pdf](docs/report/report.pdf);
[results_overview.ipynb](results_overview.ipynb) goes through its tables, figures and numbers.

## Code organization

The code runs as a pipeline: Slurm jobs in `scripts/` call the Python scripts of the numbered
folders, which write to `data/` and `results/`; the notebook and the figure scripts only read those
outputs. Each folder with a README describes its files.

| Folder or file | Content |
|---|---|
| [`01_data_download/`](01_data_download/README.md) | GEO cohorts: download, standardized CpG matrices and metadata |
| `02_clocks/` | download of the pyaging clocks |
| [`03_initial_experiments/`](03_initial_experiments/README.md) | initial experiments: the clocks on GEO cohorts, with and without missing CpGs |
| [`04_imputation/`](04_imputation/README.md) | main part: EWAS blood data, rankings (`feature_selection/`), the four methods (`ridge_meta_regressions.py`, `mlp.py`, `transformer.py`, trained by `train.py`) and their evaluation (`evaluate.py`); settings in `config.py` |
| `scripts/data/`, `scripts/imputation/` | Slurm jobs, numbered in the order in which they run |
| [`results_overview.ipynb`](results_overview.ipynb) | the report section by section: its tables, figures and the numbers of its text, from the outputs of the pipeline |
| [`docs/report/`](docs/report/README.md) | report (`report.tex` / `.pdf`) and the scripts of its figures (`fig_scripts/`) |
| [`docs/scitas/`](docs/scitas/izar.md) | notes on the EPFL clusters (Izar, Jed, Kuma) |

Not in git, written by the scripts:

| Folder | Content |
|---|---|
| `data/` | downloaded and prepared data, clocks, rankings, trained models; the files of `04_imputation/` are in `data/05_imputation/`, its former name, because the trained models store those paths |
| `results/eval/` | tables of the initial experiments |
| `results/imputation/` | metrics and clock ages of every method, and the quality control of the samples |
| `logs/` | output of the Slurm jobs |

**Data and trained models are not in the repository.** They are in our project folder on SCITAS
(`/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data`). The trained models in
particular are not pushed: they are on SCITAS, which is under maintenance, so we cannot access
them at the moment.

## Installation

Python 3.11. The versions in `requirements.txt` are those of our runs.

```bash
conda create -n MLproject1 python=3.11
conda activate MLproject1
pip install -r requirements.txt
```

The jobs activate the environment `MLproject1`; for another name set `CONDA_ENV`. Trainings,
rankings and the evaluation of the models use a CUDA GPU (we used torch 2.5.1 for CUDA 12.1).

The default data folder is the one of our project on SCITAS. Anywhere else, set it before running
anything:

```bash
export EPICLOCK_DATA=/path/to/data
```

## Reproduce the results

Run everything from the root of the repository. On a cluster, use jobs or a compute node, never
the login node. The jobs ask for the partitions and accounts that we had: the `data/` ones and
the regressions for Izar, the other `imputation/` ones for Kuma. Elsewhere, change the `#SBATCH`
lines, or run the `python` commands inside them.

```bash
mkdir -p logs

# 1. data
sbatch scripts/data/01_geo.sbatch                       # GEO cohorts (initial experiments only)
sbatch scripts/data/02_clocks.sbatch                    # clocks
sbatch scripts/data/03_ewas.sbatch                      # EWAS blood data (39 GB to download) and split

# 2. initial experiments (compute node) -> results/eval/
python 03_initial_experiments/initial_experiments.py

# 3. reconstruction -> results/imputation/
sbatch scripts/imputation/01_rankings.sbatch            # the four rankings
sbatch scripts/imputation/02_regressions.sbatch         # Meta and Ridge, 12 panels
sbatch scripts/imputation/03_train_mlp.sbatch           # 12 MLPs
sbatch scripts/imputation/04_train_transformer.sbatch   # 12 transformers
sbatch scripts/imputation/05_evaluate.sbatch            # evaluation of the trained models

# 4. figures (the first command on a compute node) -> docs/report/fig_scripts/fig_result/
python 04_imputation/explore_ewas.py "${EPICLOCK_DATA:-data}/05_imputation/ewas_blood/samples.tsv"
python docs/report/fig_scripts/make_figures.py

# 5. the report's tables, figures and numbers, step by step
jupyter notebook results_overview.ipynb
```

`sbatch` returns immediately: wait for a job to finish before submitting one that needs its
output. Step 2 needs the first two data jobs, step 3 the last two. In step 3 the rankings come
first, then 02, 03 and 04 can run together, then 05. A download or a training that was stopped
continues when its job is submitted again. The evaluation is on the test split; for the validation
split, add `--split val --out-dir results/imputation_val` to `ridge_meta_regressions.py` and
`evaluate.py`.

### The notebook without access to SCITAS

SCITAS is under maintenance, so the notebook currently reads the old test results of the report's
tables from `results/results_old_test/` (shared by the team as `results_old_test.zip`, extracted in
`results/`). With them it rebuilds Tables II and IV, the figures and the numbers of the text; the
cells that need the other files on SCITAS print "missing", and a note above each of them says so.


## AI usage

See [AI_USAGE.md](AI_USAGE.md).
