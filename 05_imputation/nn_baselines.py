#!/usr/bin/env python3
"""Neural baselines for CpG imputation, on exactly the task of classical_baselines.py: same
visible CpGs, same tuning / scored / clock target CpGs, same train subset, same metrics.

    mlp     visible CpGs (z-scores, missing = 0) -> hidden layers (ReLU, dropout) -> target CpGs
    linear  --hidden 0: no hidden layer, one linear map from the visible CpGs to the targets.
            With --weight-decay (L2) and --l1 it is an elastic net, fitted by gradient for all
            target CpGs at once (L1 by soft-thresholding the weights after each step).

Trained on the train split with AdamW in minibatches; loss = MSE of the z-scores over the
measured target values. Early stopping on the val samples, scored on the tuning CpGs only
(disjoint from the scored ones), like the choice of k / lambda in classical_baselines.py.
The network outputs only the selected target CpGs (tuning + scored + clock), not the whole
universe: the scores are the same and the output layer is much smaller.

One configuration per call: compare the val_rmse_tune column of the outputs to choose between
configurations, then report the scored rows of the best one.

Memory: the linear model has n_visible x n_targets weights (x 16 bytes with AdamW): with top50k
use --max-cpgs 5000 (50000 x 10765 weights, about 9 GB); compare it with
classical_baselines.py --max-cpgs 5000 (the 5000 scored CpGs are the first 5000 of the 50000).

Writes only to --out-dir: nn_<input set>[_<scenario>]_<config>.csv (same columns as
baselines_*.csv, plus val_rmse_tune, epochs, nonzero_w) and ..._log.csv (one row per epoch).

Usage (GPU node):
    python 05_imputation/nn_baselines.py --out-dir ~/epiclock_test/05_imputation/nn \
        --max-train 1000 --max-cpgs 5000 --tune-cpgs 1000 --epochs 3              # quick test
    python 05_imputation/nn_baselines.py --out-dir ... --hidden 1024 --dropout 0.2
    python 05_imputation/nn_baselines.py --out-dir ... --hidden 0 --max-cpgs 5000 \
        --lr 1e-4 --weight-decay 1e-4 --l1 1e-4                                   # elastic net
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classical_baselines import (GRAM_BLOCK, meta_features, rmse_mae, score_rows,  # noqa: E402
                                 select_cpgs, set_tag, split_rows, z_block)
from config import AGE_SCALE, EWAS_BLOOD, SEED  # noqa: E402
from data import load_ewas_data  # noqa: E402
from masks import scenario_hidden  # noqa: E402

PRED_BATCH = 1024


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True,
                   help="folder for the CSVs (tests: ~/epiclock_test/05_imputation/nn)")
    p.add_argument("--input-set", default=None,
                   help="key of config.INPUT_SETS or tsv:<ranking.tsv>:<k> "
                        "(default: top50k, or all with --scenarios)")
    p.add_argument("--scenarios", nargs="+", default=[],
                   help="masks.scenario_hidden names: epic 27k random10 random20 random40 random70")
    p.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                   help="splits to score (val is always used for early stopping); test only at the end")
    p.add_argument("--max-cpgs", type=int, default=50_000, help="random target CpGs scored, 0 = all")
    p.add_argument("--tune-cpgs", type=int, default=5_000, help="target CpGs for early stopping")
    p.add_argument("--max-train", type=int, default=0, help="random train subset, 0 = all (quick tests)")
    p.add_argument("--hidden", nargs="+", type=int, default=[1024],
                   help="hidden layer sizes; 0 = no hidden layer (linear model / elastic net)")
    p.add_argument("--dropout", type=float, default=0.2, help="dropout after each hidden layer")
    p.add_argument("--input-dropout", type=float, default=0.0,
                   help="dropout on the visible inputs while training (input set to the train mean)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (L2)")
    p.add_argument("--l1", type=float, default=0.0,
                   help="L1 on the weights: soft-threshold lr * l1 after each step")
    p.add_argument("--norm", default="none", choices=["none", "layer", "batch"],
                   help="normalisation after each hidden Linear: LayerNorm or BatchNorm1d. "
                        "Needed with wide hidden layers, where training diverges without it")
    p.add_argument("--clip-grad", type=float, default=0.0,
                   help="clip the gradient norm to this value after backward (0 = off)")
    p.add_argument("--with-meta", action="store_true",
                   help="append the metadata to the visible CpGs as extra input features "
                        "(age, age^2, age missing and the one-hot of sex / smoking / disease / "
                        "tissue, standardised on the train split), like the transformer runs")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200, help="maximum number of epochs")
    p.add_argument("--patience", type=int, default=10,
                   help="stop after this many epochs without a lower val tuning error")
    p.add_argument("--max-minutes", type=float, default=0,
                   help="stop training a task after this many minutes (0 = no limit); "
                        "the best epoch so far is scored")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    return p.parse_args()


# --------------------------------------------------------------------------
# DATA AND MODEL
# --------------------------------------------------------------------------
def z_matrix(data, rows, cols, fill_missing):
    """z-scores of rows x cols as float16, by blocks of columns; missing -> 0 if fill_missing,
    else NaN (targets: the loss skips them)."""
    out = np.empty((len(rows), len(cols)), np.float16)
    for a in range(0, len(cols), GRAM_BLOCK):
        z = z_block(data, rows, cols[a:a + GRAM_BLOCK])
        out[:, a:a + GRAM_BLOCK] = np.nan_to_num(z) if fill_missing else z
    return out


def build(n_in, n_out, hidden, dropout, input_dropout, norm="none"):
    layers = [nn.Dropout(input_dropout)] if input_dropout > 0 else []
    d = n_in
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if norm == "layer":
            layers.append(nn.LayerNorm(h))
        elif norm == "batch":
            layers.append(nn.BatchNorm1d(h))
        layers += [nn.ReLU(), nn.Dropout(dropout)]
        d = h
    out = nn.Linear(d, n_out)
    nn.init.zeros_(out.weight)          # starts from the train mean (z = 0), the mean baseline
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


@torch.no_grad()
def soft_threshold(model, t, rows=1024):
    """sign(w) * max(|w| - t, 0), written as w - clamp(w, -t, t) (the same values) and applied
    in place by blocks of rows: no temporary copy of the whole weight matrix, which with 100K
    visible CpGs is about 4 GB per copy."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            for w in m.weight.split(rows):
                w.sub_(w.clamp(-t, t))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(x[a:a + PRED_BATCH].float())
                      for a in range(0, len(x), PRED_BATCH)]).cpu().numpy()


def train(model, x_tr, y_tr, x_va, tune_err, args, dev, log):
    """AdamW in minibatches, early stopping on tune_err(val predictions). Leaves the best
    weights in model and returns (best tuning error, best epoch)."""
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(SEED)
    n = len(x_tr)
    best, best_epoch, best_state = np.inf, 0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        tot = torch.zeros((), device=dev)
        for a in range(0, n, args.batch):
            b = perm[a:a + args.batch]
            y = y_tr[b].float()
            ok = ~torch.isnan(y)
            err = (model(x_tr[b].float()) - torch.nan_to_num(y)) * ok
            loss = err.square().sum() / ok.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step()
            if args.l1 > 0:
                soft_threshold(model, args.lr * args.l1)
            tot += loss.detach() * len(b)
        val = tune_err(predict(model, x_va))
        sec = time.time() - t0
        log.append({"epoch": epoch, "train_mse_z": float(tot) / n, "val_rmse_tune": val,
                    "seconds": round(sec, 1)})
        print(f"  epoch {epoch:3d}  train mse(z) {float(tot) / n:.4f}  "
              f"val rmse (tuning CpGs) {val:.4f}  ({sec:.0f}s)", flush=True)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
        if args.max_minutes and sec > 60 * args.max_minutes:
            print("  time limit reached", flush=True)
            break
    if best_state is None:
        raise SystemExit("no finite val error: training diverged, try a lower --lr")
    model.load_state_dict(best_state)
    return best, best_epoch


# --------------------------------------------------------------------------
# ONE TASK (input set x scenario)
# --------------------------------------------------------------------------
def run(data, args, in_name, scen, tr, evals, dev):
    t_start = time.time()
    tag = set_tag(in_name) if scen is None else f"{set_tag(in_name)}_{scen}"
    hidden = [h for h in args.hidden if h > 0]
    method = "mlp" if hidden else "linear"
    config = (f"{method}_h{'-'.join(map(str, hidden)) or 0}_do{args.dropout}_ido{args.input_dropout}"
              f"_wd{args.weight_decay}_l1{args.l1}_lr{args.lr}"
              + (f"_norm{args.norm}" if args.norm != "none" else "")
              + (f"_cg{args.clip_grad}" if args.clip_grad > 0 else "")
              + ("_meta" if args.with_meta else ""))
    vis_idx, q_idx, cols, info = select_cpgs(data, in_name, scen, args.tune_cpgs, args.max_cpgs)
    print(f"\n=== {tag} | {config}: {info} | train {len(tr)} | "
          + " | ".join(f"{s} {len(r)}" for s, r in evals.items()), flush=True)

    def to_dev(a):
        return torch.from_numpy(a).to(dev)

    # --with-meta: the metadata become extra input columns, standardised on the train split.
    # Without standardising, one-hots (0/1) and age (about 0.5) sit next to CpG z-scores of
    # unit sd and the first layer would barely weigh them.
    n_meta = 0
    if args.with_meta:
        age_fill = float(np.nanmean(data.samples["age"].to_numpy(float)[tr])) / AGE_SCALE
        f_tr = meta_features(data, tr, age_fill)
        mu, sd = f_tr.mean(0), f_tr.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)              # constant columns stay at 0
        n_meta = f_tr.shape[1]
        if args.input_dropout > 0:
            print(f"  WARNING: --input-dropout {args.input_dropout} also drops the {n_meta} "
                  "metadata columns, not only the CpGs", flush=True)

    def inputs(rows):
        z = z_matrix(data, rows, vis_idx, fill_missing=True)
        if n_meta == 0:
            return z
        f = ((meta_features(data, rows, age_fill) - mu) / sd).astype(np.float16)
        return np.concatenate([z, f], axis=1)

    x_tr = to_dev(inputs(tr))
    y_tr = to_dev(z_matrix(data, tr, q_idx, fill_missing=False))
    x_ev = {s: to_dev(inputs(r)) for s, r in evals.items()}
    truth = {s: data.X[np.ix_(r, q_idx)].astype(np.float32) for s, r in evals.items()}
    mean_q, sdz_q = data.mean[q_idx], data.sdz[q_idx]
    t_cols = cols["tune"]

    def tune_err(pred_val):
        return rmse_mae(pred_val[:, t_cols], truth["val"][:, t_cols], mean_q[t_cols], sdz_q[t_cols])[0]

    torch.manual_seed(SEED)
    model = build(len(vis_idx) + n_meta, len(q_idx), hidden, args.dropout, args.input_dropout,
                  args.norm).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  data ready in {time.time() - t_start:.0f}s | {n_par / 1e6:.0f}M parameters "
          f"(about {16 * n_par / 2**30:.1f} GB with AdamW)", flush=True)

    t0 = time.time()
    log = []
    best, best_epoch = train(model, x_tr, y_tr, x_ev["val"], tune_err, args, dev, log)
    sec = time.time() - t0
    preds = {s: predict(model, x_ev[s]) for s in evals}
    first = next(m for m in model.modules() if isinstance(m, nn.Linear))
    nonzero = float((first.weight != 0).float().mean())

    res = pd.DataFrame(score_rows(method, f"{config}_ep{best_epoch}", preds, truth,
                                  mean_q, sdz_q, cols, sec))
    res.insert(0, "scenario", scen or "none")
    res.insert(0, "input_set", set_tag(in_name))
    res.insert(2, "n_visible", len(vis_idx))
    res["with_meta"] = bool(args.with_meta)
    res["val_rmse_tune"] = best
    res["epochs"] = best_epoch
    res["nonzero_w"] = nonzero
    out = args.out_dir / f"nn_{tag}_{config}.csv"
    res.to_csv(out, index=False)
    pd.DataFrame(log).to_csv(args.out_dir / f"nn_{tag}_{config}_log.csv", index=False)
    print(f"\n{tag} | {config}: best epoch {best_epoch}, val rmse (tuning CpGs) {best:.4f}, "
          f"non-zero weights of the first layer {nonzero:.3f}")
    print(res.pivot_table(index=["method"], columns=["eval_set", "cpgs"], values="rmse",
                          sort=False).round(4).to_string())
    print(f"wrote {out} | {time.time() - t_start:.0f}s", flush=True)
    del x_tr, y_tr, x_ev, model
    if dev.type == "cuda":
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    in_name = args.input_set or ("all" if args.scenarios else "top50k")
    for scen in args.scenarios:
        scenario_hidden(scen, pd.DataFrame({"on_epic": [True], "on_27k": [True]}))  # name check
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu (no GPU)'}",
          flush=True)
    t_start = time.time()
    data = load_ewas_data(args.data_dir, splits=sorted({"train", "val", *args.splits}))

    tr, evals = split_rows(data, args.max_train, args.splits)
    for scen in args.scenarios or [None]:
        run(data, args, in_name, scen, tr, evals, dev)
    print(f"\ntotal {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
