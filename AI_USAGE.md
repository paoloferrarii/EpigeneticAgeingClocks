# AI usage

We developed the core logic ourselves: experiment design, method choices,
exploratory notebooks, and the scientific interpretation of results. We then
used **Claude** (Anthropic) and **Cursor (Composer)** to move ideas into
reusable scripts, clean them up, and integrate them across the repo. Analysis
notebooks such as `demo_pipeline.ipynb`, `report_results.ipynb`, and
`06_downstream/downstream_applications.ipynb` are our own work (with occasional
assistant help on plotting or boilerplate).

We relied on these tools more heavily for:

- **Data / GEO plumbing:** parts of `01_data_download/` (selection, download,
  metadata standardization) and EWAS build helpers under `05_imputation/`
  (`download_ewas.py`, `build_ewas.py`, splits).
- **Imputation & feature selection:** drafting and refactoring longer modules
  under `05_imputation/` and `05_imputation/feature_selection/` (baselines,
  training/eval loops, ranking methods).
- **Eval & downstream:** helpers in `04_eval/` and `06_downstream/` (clock-age
  eval, disease-after-recon, ridge weight diagnostics), plus Slurm wrappers in
  `scripts/`.
- **Report tooling:** `docs/report/make_report_figures.py`, LaTeX drafting /
  editing of `docs/report/groupML4Science-submission.tex`, and short docs
  (README / SCITAS notes).
- **Repo glue:** path helpers in `shared/`, environment notes, and
  reproducibility snippets.

We reviewed these parts, made the final decisions on methods and claims, and
can explain and defend all of the code. Numerical tables and figures come from
our evaluation outputs (`05_imputation/risultati_*.csv` / `.md`,
`results/eval/*.csv`, `_clock_ages_summary/*/eval_ewas_test.csv`,
`docs/eval/week_results.md`), not from model-invented numbers.

A short disclosure also appears in the report appendix
(`docs/report/groupML4Science-submission.tex`).
