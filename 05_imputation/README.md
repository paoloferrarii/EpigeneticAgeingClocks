# CpG imputation (architecture B)

Reconstruct missing CpGs (a whole CpG absent, like on another array) from the other CpGs and
the metadata (age, sex, smoking), then check what the reconstruction does to the clocks.

- **Input**: the CpGs of an input set, size configurable (`config.INPUT_SETS`: all, prefiltered,
  top 300K / 150K / 50K by variance). Hidden CpGs are left out of the encoder.
- **Output**: any CpG of the 450K universe (always the full universe).
- **Model** (`model.py`), encoder-decoder trained like a masked autoencoder (MAE):
  - each CpG of the universe has one learned embedding; the genomic position is used only to
    form groups of consecutive CpGs;
  - encoder: embedding + value of the visible CpGs;
  - decoder: all universe CpGs, encoder output at the visible ones and `[MASK]` elsewhere;
  - each block: local self-attention inside the groups (shifted groups every other block),
    global self-attention between group tokens and metadata tokens, each CpG cross-attends
    to the group tokens;
  - training: one random mask per batch; loss on every measured CpG that was not visible.
- **Baselines** (`baselines.py`): median, KNN, kernel ridge.
- **Evaluation** (`evaluate.py`): beta RMSE on the hidden CpGs, and clock(complete) vs
  clock(reconstructed) for Horvath 2013, Hannum, PhenoAge (MAE, bias, correlation of age
  acceleration). Scenarios: EPIC gap, 27K gap, random 10-70 % of CpGs. Splits: test (20 % of
  each dataset), heldout (one whole dataset, `config.HELDOUT`), real (EPIC GSE157131).

## Files

| File | Role |
|---|---|
| `config.py` | paths, dataset list (TODO: new 450K datasets, held-out choice), model/training defaults |
| `download_annotation.py` | 450K/EPIC/27K manifests + probe mask (Zhou InfiniumAnnotation) -> `data/annotation/cpg_annotation.tsv.gz` |
| `build_dataset.py` | standardized datasets -> `data/05_imputation/` (X/<GSE>.npy float16, samples.tsv, cpg.tsv.gz with train stats) |
| `data.py`, `masks.py` | loading, input sets, z-scores, evaluation scenarios, training masks |
| `model.py` | architecture B, checkpoint I/O, `reconstruct()` |
| `train.py` | training (AMP, gradient checkpointing, resume from `last.pt`), `--bench` for memory/speed |
| `baselines.py` | median / knn / ridge |
| `evaluate.py` | metrics for a model run or a baseline -> `data/05_imputation/runs/<name>/eval_*.csv` |

## Run on Izar (from the project folder)

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
sbatch scripts/izar_imputation_prep.sh                                   # 1. annotations + dataset
sbatch scripts/izar_imputation_train.sh --run bench --input-set all --bench   # 2. memory / speed
sbatch scripts/izar_imputation_eval.sh --method median --splits test heldout real   # 3. baselines
sbatch scripts/izar_imputation_eval.sh --method ridge --splits test heldout real
sbatch scripts/izar_imputation_train.sh --run b_all --input-set all      # 4. training
sbatch scripts/izar_imputation_eval.sh --method b_all --splits test heldout real    # 5. evaluation
sbatch scripts/izar_imputation_eval.sh --method b_all --no-meta --splits test heldout
```

Training resumes from `last.pt` if the same `--run` is submitted again (24 h job limit).
Smaller input sets: `--run b_top150k --input-set top150k`, etc.
Model without metadata at training: `--run b_all_nometa --input-set all --meta-drop 1.0`.

## Notes

- Selection of the input CpGs is clock-agnostic; the clocks are only used in evaluation.
- Validation (`val`) uses the same random masks as training (up to 70 %, 27K gap), so its loss
  is not comparable with the evaluation scenarios: compare methods with `evaluate.py`.
