# IEEE report (CS-433 ML4Science)

Main deliverable: `groupML4Science-submission.tex` (+ `literature.bib`).
Keep `IEEEtran.cls` / `IEEEtran.bst` unchanged. Template reference:
`latex-template.tex` (do not overwrite).

## Compile

From this directory (TeX Live / MacTeX):

```bash
pdflatex groupML4Science-submission
bibtex groupML4Science-submission
pdflatex groupML4Science-submission
pdflatex groupML4Science-submission
```

On SCITAS (no system TeX), tectonic works after
`conda activate texreport` (env created for this report):

```bash
ssh kl009 'source ~/miniconda3/etc/profile.d/conda.sh && \
 conda activate texreport && \
 cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/docs/report && \
 tectonic groupML4Science-submission.tex'
```

## Figures (`figures/`)

| File | Role |
|------|------|
| `fig_pipeline.pdf` | Pipeline schematic |
| `fig_model_comparison.pdf` | Ridge / KNN / neural vs $K$ |
| `fig_proxy_ranking.pdf` | Panel proxy ranking @50k |
| `fig_clock_incomplete_fills.pdf` | Zero vs median fills (main) |
| `fig_clock_pred_vs_age.png` | Pred vs age sanity (appendix) |
| `fig_ridge_weight_ablation.pdf` | Ridge |w| mass + query ablation (appendix) |

Regenerate (on **kl009**, not login):

```bash
ssh kl009 'cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry && \
 python docs/report/make_report_figures.py'
```

## Authoritative numbers

- Reconstruction: `../../05_imputation/risultati_25k_50k_100k.csv`,
 `../../05_imputation/risultati_baselines.md`
- Clock / policy / gold: `../../results/eval/*.csv`,
 `../../docs/eval/week_results.md`
- Closed-loop ages (ridge + neural): 
 `../../data/05_imputation/runs/_clock_ages_summary/*/eval_ewas_test.csv`
- Disease after recon (matched n=412): 
 `../../results/eval/disease_GSE42861_ewas_complete_matched.csv`, 
 `../../results/eval/disease_GSE42861_reconstructed_ridge50k.csv`

## Submission checklist (mlcourse.epfl.ch)

- [ ] Title on PDF and web form
- [ ] Author names + EPFL emails on form
- [ ] Main body ≤4 pages; ethics + refs + AI appendix allowed extras
- [ ] GitHub tree URL with final commit hash
- [ ] Root project README for install / data / train / eval
- [ ] AI usage appendix present (short note + repo `AI_USAGE.md`)
- [ ] Ethical risks section present (200-400 words)
