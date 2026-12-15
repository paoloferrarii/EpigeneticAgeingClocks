# Downstream: closed-loop clocks and disease after recon

Scripts that take a trained panel+imputer and ask whether **clock ages** and
**disease AgeAccel** survive reconstruction.

**Rule:** code can live in any checkout. Data always comes from `EPICLOCK_DATA`
(same as `05_imputation/config.py`). Default:

`/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data`

```bash
export EPICLOCK_DATA=/work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry/data
```

| Path | Role |
|------|------|
| `paths.py` | DATA, RESULTS, CLOCK_AGES, panel defaults |
| `ops.py` | Ridge: `ages`, `disease`, `diag` |
| `run_clock_age_eval.py` | Neural eval into `_clock_ages_summary/` |
| `downstream_applications.ipynb` | Main story (reads cached CSVs) |
| `ridge_weight_ablation.ipynb` | Top-k vs random-k ridge ablation |

## Outputs

| Path | What |
|------|------|
| `data/05_imputation/runs/_clock_ages_summary/<run>/eval_ewas_test.csv` | Per-clock `mae_vs_complete`, `r_ageaccel`, biases |
| `.../eval_ewas_test_ages.csv` | Per-sample complete vs recon ages |
| `results/eval/disease_GSE42861_ewas_complete_matched.csv` | RA AgeAccel on matched complete EWAS (`n=412`) |
| `results/eval/disease_GSE42861_reconstructed_ridge50k.csv` | Same after ridge@50k recon |
| `results/eval/ridge_weight_diagnostics_cluster50k/` | Primal/dual CSVs, ablation, summary |

Numbers and tables: `docs/eval/week_results.md` §§6-7.

## Run (compute node / sbatch)

Edit notebooks from `~/EpigeneticAgeingClocks`. Sbatch jobs `cd` to the
`/work/.../ML4Science_Barry` checkout; keep that copy in sync before submitting.

Neural (reads `best.pt` from the original run dir; writes into `_clock_ages_summary/`):

```bash
python 06_downstream/run_clock_age_eval.py \
  --run cluster_hybrid_complete_d32 --split test
```

Ridge clock ages (~46G RAM; use sbatch on Kuma):

```bash
sbatch scripts/kuma_ridge_clock_ages.sbatch
# or one panel:
python 06_downstream/ops.py ages \
  --input-set tsv:data/feature_rankings_v2/cluster_hybrid_complete.tsv:50000
```

Disease after recon:

```bash
sbatch scripts/kuma_disease_after_recon.sbatch
# or:
python 06_downstream/ops.py disease
```

## Ridge weight diagnostics (top-k domination check)

Dual-kernel ridge has no stored per-CpG weights. Recover effective primal `|w|`
for clock targets, dual `|α|` over train samples, and query-side top-10/100 ablation:

```bash
sbatch scripts/kuma_ridge_weight_diagnostics.sbatch
# or:
python 06_downstream/ops.py diag --ablate-ks 10 100
```

Analysis: `ridge_weight_ablation.ipynb`. Story tables: `downstream_applications.ipynb`.
