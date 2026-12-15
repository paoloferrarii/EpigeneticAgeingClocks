# Downstream: closed-loop clocks and disease after recon

Scripts that take a trained panel+imputer and ask whether **clock ages** and
**disease AgeAccel** survive reconstruction.

## Outputs

| Path | What |
|------|------|
| `data/05_imputation/runs/_clock_ages_summary/<run>/eval_ewas_test.csv` | Per-clock `mae_vs_complete`, `r_ageaccel`, biases |
| `.../eval_ewas_test_ages.csv` | Per-sample complete vs recon ages |
| `results/eval/disease_GSE42861_ewas_complete_matched.csv` | RA AgeAccel on matched complete EWAS (`n=412`) |
| `results/eval/disease_GSE42861_reconstructed_ridge50k.csv` | Same after ridge@50k recon |

Numbers and tables: `docs/eval/week_results.md` §§6-7. 
Notebook walkthrough: `downstream_applications.ipynb`.

## Run (compute node / sbatch)

Neural (reads `best.pt` from the original run dir; writes into `_clock_ages_summary/`):

```bash
python 06_downstream/run_clock_age_eval.py \
 --run cluster_hybrid_complete_d32 --split test
```

Ridge (lean path; needs ~46G: use `scripts/kuma_ridge_clock_ages.sbatch`):

```bash
sbatch scripts/kuma_ridge_clock_ages.sbatch
# or one panel:
python 06_downstream/run_ridge_clock_ages_lean.py \
 --panel cluster_hybrid_complete --k 50000
```

Disease after recon:

```bash
sbatch scripts/kuma_disease_after_recon.sbatch
# or:
python 06_downstream/run_disease_after_recon.py
```

## Ridge weight diagnostics (top-k domination check)

Dual-kernel ridge has no stored per-CpG weights. Recover effective primal `|w|`
for clock targets, dual `|α|` over train samples, and query-side top-10/100 ablation:

```bash
sbatch scripts/kuma_ridge_weight_diagnostics.sbatch
# or:
python 06_downstream/ridge_weight_diagnostics.py
```

Outputs: `results/eval/ridge_weight_diagnostics_cluster50k/`. 
Notebook section **1d** in `downstream_applications.ipynb`.

## Status (2026-12-15)

- 5 neural + 5 ridge clock-age summaries filled under `_clock_ages_summary/`.
- Ridge primary (`cluster_hybrid_complete`): Horvath/Hannum/PhenoAge
 `mae_vs_complete` ≈ 2.89 / 2.74 / 3.85 y; neural on the same panel ≈ 13 / 12 / 16 y.
- Matched disease: PhenoAge `beta_dis` +2.53 (complete) vs +2.42 (ridge recon), `n=412`.
- Ridge weight diagnostics: primal top-1000 L1 ≈ 2.8%; query-side top-100
 ΔMAE ≈ 0.77 y vs ≈ 0.01 y for random-100 (`ridge_weight_diagnostics_cluster50k/`).
