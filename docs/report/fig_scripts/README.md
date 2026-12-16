# Figures of the report

One file per topic, each with the function that draws its figures. `make_figures.py` calls them
all and writes `fig_result/`; a function can also be imported on its own.

| File | Figure of the report |
|---|---|
| `quality_control.py` | `fig_qc_before_after` |
| `architecture.py` | `fig_architecture` |
| `training.py` | `fig_training_curves` |
| `clocks.py` | `fig_clock_methods_100k`, `fig_clock_methods` |
| `style.py` | colours, labels and saving, shared by all of them |
| `data.py` | where the result files are read, and their names |

```bash
python docs/report/fig_scripts/make_figures.py                 # every figure, in fig_result/
python docs/report/fig_scripts/make_figures.py --panel svd_qr  # clocks on another panel
```

`--results-dir`, `--runs-dir` and `--explore-dir` say where to read; the defaults are in
`data.py`. Only `fig_architecture` needs no result file: it is a schematic. A figure whose
results are missing is skipped with a message, and in `fig_clock_methods` a single missing run
becomes a "missing" box, so the figure can be drawn before every run is finished.

`fig_result/` is not in git: it is rebuilt from the results. The report reads `figures/`, so
copy a figure there once it is the one you want.
