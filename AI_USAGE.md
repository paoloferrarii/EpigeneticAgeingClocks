# AI usage

We used **Claude** (Anthropic, mainly through Claude Code) and **Cursor (Composer)**.

**Our work.** The research question, the experimental design, the choice of methods, rankings and
metrics, the runs on the cluster, and the interpretation of the results.

**Written or rewritten with AI assistance, under our direction:**

- **Data** (`01_data_download/`, `02_clocks/`, EWAS scripts of `04_imputation/`): parts of the
  download, conversion and metadata standardization code.
- **Reconstruction** (`04_imputation/`): drafting of the longer modules (rankings, regressions,
  models, training, evaluation), then a refactoring of the whole folder.
- **Initial experiments** (`03_initial_experiments/`): the original notebook and analyses were ours. For the
  submission Claude rewrote them as one module and a shorter notebook, reusing our experiments.
- **Slurm jobs** (`scripts/`), **figure scripts** (`docs/report/fig_scripts/`) and **READMEs**.
- **Report**: polishing of our text, LaTeX formatting and grammar corrections.
- **Checks**: Claude compared old and new versions of refactored code on small synthetic data.

We reviewed the code and the text, decided on methods and claims, and take responsibility for all
of it. The numbers in tables and figures come from the output of our evaluation scripts.

A short disclosure is also in the appendix of the report (`docs/report/report.tex`).
