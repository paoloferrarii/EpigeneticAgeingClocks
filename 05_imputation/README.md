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
| `download_annotation.py` | 450K/EPIC/27K manifests + probe mask (Zhou InfiniumAnnotation) -> `data/annotation/cpg_annotation.tsv.gz` |
| `dataset.py` | data in RAM (`MethylationData`), PyTorch dataset for the `DataLoader` (`MethylationDataset`), panel, z-scores |
| `imputer.py` | interface of the models: `loss`, `errors`, `predict`, `save`, `load` |
| `mlp.py`, `transformer.py` | one model each (`MLPImputer`, `TransformerImputer`) |
| `train.py` | training of both models (AMP, resume from `last.pt`) -> `<runs-dir>/<run>/` |
| `ridge_meta_regressions.py` | fit and evaluation of meta and ridge |
| `evaluate.py` | metrics shared by every method; evaluation of the `train.py` runs |

Both write `<out-dir>/<name>.csv` (one row) and `<name>_clock_ages.csv` (one row per sample).

## Run on Izar (from the project folder)

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
sbatch scripts/izar_imputation_prep.sh                                   # 1. annotations
bash scripts/submit_feature_selection.sh                                 # 2. rankings (GPU)
# 3. training of each model on a panel
sbatch scripts/izar_imputation_train.sh --model transformer --run svd_qr_d16 \
    --ranking <ranking.tsv> --k 50000
sbatch scripts/izar_imputation_train.sh --model mlp --run mlp_svd_qr_50k \
    --ranking <ranking.tsv> --k 50000
# 4. evaluation on test
sbatch scripts/izar_imputation_eval.sh --runs svd_qr_d16 mlp_svd_qr_50k --out-dir <dir>
python 05_imputation/ridge_meta_regressions.py --ranking <ranking.tsv> --k 50000 \
    --out-dir <dir>                                                      # CPU node
```

Training resumes from `last.pt` if the same `--run` is submitted again (24 h job limit).

## Notes

- Selection of the input CpGs is clock-agnostic; the clocks are only used in evaluation.
- `train.py` uses the validation split only to choose the checkpoint and to stop, and does not
  clip the predictions to [0, 1]: the numbers to compare are those of `evaluate.py`.
