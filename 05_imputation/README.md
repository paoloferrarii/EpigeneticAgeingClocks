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
- **Baselines**, all with the metadata: `baselines.py` (meta = metadata only; ridge = meta +
  kernel ridge on its residual) and `mlp.py` (MLP on the visible CpGs + the metadata).
- **Evaluation** (`evaluate.py`), the same for every method: `select_cpgs` (visible, tuning,
  scored and clock CpGs of an input set, same seed for all), `score_rows` (beta RMSE / MAE)
  and `clock_eval` (Horvath 2013, Hannum, PhenoAge on the complete data vs with the target
  clock CpGs reconstructed: MAE, bias, correlation of age acceleration). `baselines.py` and
  `mlp.py` call them at the end of their run; `evaluate.py` itself scores the transformer runs.

## Files

| File | Role |
|---|---|
| `config.py` | paths, split settings, model/training defaults |
| `download_annotation.py` | 450K/EPIC/27K manifests + probe mask (Zhou InfiniumAnnotation) -> `data/annotation/cpg_annotation.tsv.gz` |
| `data.py`, `masks.py` | loading, input sets, z-scores, evaluation scenarios, training masks |
| `model.py` | architecture B, checkpoint I/O, `reconstruct()` |
| `train.py` | training (AMP, gradient checkpointing, resume from `last.pt`), `--bench` for memory/speed |
| `baselines.py` | meta and ridge -> `--out-dir/baselines_*.csv` (+ `_tuning`, `_clocks`, `_clock_ages`) |
| `mlp.py` | MLP -> `--out-dir/nn_*.csv` (+ `_log`, `_clocks`, `_clock_ages`) |
| `evaluate.py` | shared task and metrics; transformer runs -> `--out-dir/runs_*.csv` (+ `runs_check_*`, `_clocks`, `_clock_ages`) |

## Run on Izar (from the project folder)

```bash
cd /work/scitas-share/FellayMultiOmic/CS433/ML4Science_Barry
sbatch scripts/izar_imputation_prep.sh                                   # 1. annotations
sbatch scripts/izar_imputation_train.sh --run bench --input-set all --bench   # 2. memory / speed
sbatch scripts/izar_imputation_train.sh --run b_all --input-set all      # 3. training
sbatch scripts/izar_imputation_eval.sh --out-dir <dir> --runs b_all --splits val test --max-cpgs 0  # 4. evaluation
python 05_imputation/baselines.py --out-dir <dir> --input-set <set> --splits val test \
    --max-cpgs 0 --methods meta ridge                                    # baselines (CPU node)
python 05_imputation/mlp.py --out-dir <dir> --input-set <set> --splits val test \
    --max-cpgs 0 --hidden 16                                             # MLP (GPU node)
```

Training resumes from `last.pt` if the same `--run` is submitted again (24 h job limit).
Smaller input sets: `--run b_top150k --input-set top150k`, etc.

## Notes

- Selection of the input CpGs is clock-agnostic; the clocks are only used in evaluation.
- Validation (`val`) uses the same random masks as training (up to 70 %, 27K gap), so its loss
  is not comparable with the evaluation scenarios: compare methods with `evaluate.py`.
