# CpG imputation (architecture B)

Reconstruct the CpGs of the 450K array from a smaller measured panel and the metadata (age,
sex, smoking, disease, tissue), then check what the reconstruction does to the clocks.

- **Input**: the panel, i.e. the first K CpGs of a ranking written by `feature_selection/`.
- **Output**: any CpG of the 450K universe (always the full universe).
- **Models** (`imputer.py`: shared interface), one class each, trained by the same `train.py`:
  - `mlp.py`: panel z-scores and metadata through one hidden layer to every target;
  - `transformer.py`, encoder-decoder trained like a masked autoencoder (MAE):
    - each CpG of the universe has one learned embedding; the genomic position is used only
      to form groups of consecutive CpGs;
    - encoder: embedding + value of the panel CpGs;
    - decoder: all universe CpGs, encoder output at the panel ones and `[MASK]` elsewhere;
    - each block: local self-attention inside the groups (shifted groups every other block),
      global self-attention between group tokens and metadata tokens, each CpG cross-attends
      to the group tokens.
- **Training** (`train.py`), the same loop for both: epochs over the train split with AdamW,
  early stopping on the validation z-MSE, which also picks `best.pt`. Defaults of the report in
  `config.MLP_CONFIG` / `config.TRANSFORMER_CONFIG`, every value overridable from the command line.
- **Regressions** (`ridge_meta_regressions.py`): meta (metadata only) and ridge (meta + kernel
  ridge on its residual, lambda chosen on validation). Fitted and evaluated in the same run,
  because their matrices are too large to be saved.
- **Evaluation** (`evaluate.py`): `evaluate()` receives only the predictions, so the metrics and
  the target CpGs are the same for the four methods: beta RMSE, z-MSE and, for Horvath 2013,
  Hannum and PhenoAge, the mean absolute difference between the age on the true vector and on
  the reconstructed one.

## Files

| File | Role |
|---|---|
| `feature_selection/run_rankings.py` | the four rankings ([methods](feature_selection_methods.md)) -> `data/05_imputation/rankings/<ranking>.tsv` |
| `config.py` | paths, split settings, model/training defaults |
| `download_ewas.py` | EWAS Data Hub bundles -> `data/ewas_datahub/` |
| `build_ewas.py` | the blood samples of the bundles -> `data/05_imputation/ewas_blood/` (`beta.npy`, `samples.tsv`) |
| `make_split.py` | metadata cleaning, sample filters and split -> `split.tsv`, `split_info.json` |
| `explore_ewas.py` | quality control plots and table, before or after the filters |
| `download_annotation.py` | 450K/EPIC/27K manifests + probe mask (Zhou InfiniumAnnotation) -> `data/annotation/cpg_annotation.tsv.gz` |
| `dataset.py` | data in RAM (`MethylationData`), PyTorch dataset for the `DataLoader` (`MethylationDataset`), panel, z-scores |
| `imputer.py` | interface of the models: `loss`, `errors`, `predict`, `save`, `load` |
| `mlp.py`, `transformer.py` | one model each (`MLPImputer`, `TransformerImputer`) |
| `train.py` | training of both models (AMP, resume from `last.pt`) -> `<runs-dir>/<run>/` |
| `ridge_meta_regressions.py` | fit and evaluation of meta and ridge |
| `evaluate.py` | metrics shared by every method; evaluation of the `train.py` runs |

Both write `<out-dir>/<name>.csv` (one row) and `<name>_clock_ages.csv` (one row per sample).

## Run (from the project folder)

```bash
mkdir -p logs
sbatch scripts/data/02_clocks.sbatch                    # clocks, for the evaluation
sbatch scripts/data/03_ewas.sbatch                      # annotation, EWAS data, split
sbatch scripts/imputation/01_rankings.sbatch            # the four rankings
sbatch scripts/imputation/02_regressions.sbatch         # meta and ridge, on Izar
sbatch scripts/imputation/03_train_mlp.sbatch           # 12 MLPs
sbatch scripts/imputation/04_train_transformer.sbatch   # 12 transformers
sbatch scripts/imputation/05_evaluate.sbatch            # test evaluation of the trained models
```

Each step needs the output of the previous ones, except that 02, 03 and 04 of `imputation/` can
run together. Steps 02 and 05 write to `results/imputation/`. To submit one panel at a time:
`train_one.sbatch` and `regression_one.sbatch`.

Training resumes from `last.pt` if the same `--run` is submitted again.

## Notes

- Selection of the input CpGs is clock-agnostic; the clocks are only used in evaluation.
- `train.py` uses the validation split only to choose the checkpoint and to stop, and does not
  clip the predictions to [0, 1]: the numbers to compare are those of `evaluate.py`.
