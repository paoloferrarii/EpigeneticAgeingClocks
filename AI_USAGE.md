# AI usage

We developed the core logic ourselves: experiment design, method choices,
exploratory notebooks, and the scientific interpretation of results. We then
used **Claude** (Anthropic) and **Cursor (Composer)** to move ideas into
reusable scripts, clean them up, and integrate them across the repo. The analysis
notebook `04_eval/comparing_clocks.ipynb` is our own work (with occasional
assistant help on plotting or boilerplate).

We relied on these tools more heavily for:

- **Data / GEO plumbing:** parts of `01_data_download/` (selection, download,
  metadata standardization) and EWAS build helpers under `05_imputation/`
  (`download_ewas.py`, `build_ewas.py`, splits).
- **Imputation & feature selection:** drafting and refactoring longer modules
  under `05_imputation/` and `05_imputation/feature_selection/` (regressions,
  training/eval loops, ranking methods).
- **Eval:** helpers in `04_eval/` and Slurm wrappers in `scripts/`.
- **Report tooling:** figure scripts, LaTeX drafting / editing of `docs/report/report_merged.tex`, and short docs
  (README / SCITAS notes).
- **Repo glue:** environment notes and
  reproducibility snippets.

We reviewed these parts, made the final decisions on methods and claims, and
can explain and defend all of the code. Numerical tables and figures come from
our evaluation outputs, not from model-invented numbers.

A short disclosure also appears in the report appendix
(`docs/report/report_merged.tex`).
