# IEEE report (CS-433 ML4Science)

Main deliverable: `report_merged.tex` (+ `literature.bib`).
Keep `IEEEtran.cls` / `IEEEtran.bst` unchanged.

## Compile

From this directory (TeX Live / MacTeX):

```bash
pdflatex report_merged
bibtex report_merged
pdflatex report_merged
pdflatex report_merged
```

On SCITAS (no system TeX), tectonic works after
`conda activate texreport` (env created for this report):

```bash
ssh kl009 'source ~/miniconda3/etc/profile.d/conda.sh && \
 conda activate texreport && \
 cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/docs/report && \
 tectonic report_merged.tex'
```

## Figures

`figures/` holds the PDFs the report includes. They are drawn by the scripts of
[`fig_scripts/`](fig_scripts/README.md), which write to `fig_scripts/fig_result/`:

```bash
python docs/report/fig_scripts/make_figures.py
```

| File | Content | Script |
|------|---------|--------|
| `fig_qc_before_after` | sample quality control | `fig_scripts/quality_control.py` |
| `fig_architecture` | transformer schematic | `fig_scripts/architecture.py` |
| `fig_error_vs_k` | beta RMSE and gain over Meta, by panel size | `fig_scripts/reconstruction.py` |
| `fig_clock_methods_100k` | Horvath age, 100k panel | `fig_scripts/clocks.py` |
| `fig_clock_methods` | Horvath age, all panel sizes | `fig_scripts/clocks.py` |

## Submission checklist (mlcourse.epfl.ch)

- [ ] Title on PDF and web form
- [ ] Author names + EPFL emails on form
- [ ] Main body ≤4 pages; ethics + refs + AI appendix allowed extras
- [ ] GitHub tree URL with final commit hash
- [ ] Root project README for install / data / train / eval
- [ ] AI usage appendix present (short note + repo `AI_USAGE.md`)
- [ ] Ethical risks section present (200-400 words)
