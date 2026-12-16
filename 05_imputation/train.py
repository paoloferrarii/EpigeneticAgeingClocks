#!/usr/bin/env python3
"""Train an imputer (mlp.MLPImputer or transformer.TransformerImputer) on the EWAS blood data.

The same loop trains both models: it only calls model.loss(batch) and model.errors(batch)
(imputer.Imputer), so it does not need to know which model it has. Both are trained by epochs
over the train split with AdamW, and both stop early when the validation z-MSE has not improved
for `patience` epochs.

Defaults: config.MLP_CONFIG / config.TRANSFORMER_CONFIG (the runs of the report). Every value of
their "model" and "train" sections can be overridden from the command line, e.g. --d 32 --heads 4.

Written in <runs-dir>/<run>/:
    config.json   model name, panel and the two configurations, for evaluate.py
    best.pt       lowest validation z-MSE (the checkpoint to evaluate)
    last.pt       last epoch, with the optimizer: resubmitting the same --run resumes from it
    log.tsv       one row per epoch: train MSE, validation z-MSE and beta RMSE, seconds

Usage (GPU node):
    python 05_imputation/train.py --model mlp --run mlp_svd_qr_50k \
        --ranking <dir>/svd_qr.tsv --k 50000
    python 05_imputation/train.py --model transformer --run svd_qr_d16 \
        --ranking <dir>/svd_qr.tsv --k 50000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EWAS_BLOOD, MLP_CONFIG, RUNS_DIR, SEED, TRANSFORMER_CONFIG  # noqa: E402
from dataset import MethylationData, MethylationDataset, load_panel  # noqa: E402
from mlp import MLPImputer  # noqa: E402
from transformer import TransformerImputer  # noqa: E402

MODELS = {"mlp": (MLPImputer, MLP_CONFIG), "transformer": (TransformerImputer, TRANSFORMER_CONFIG)}


# --------------------------------------------------------------------------
# COMMAND LINE
# --------------------------------------------------------------------------
def _bool(s: str) -> bool:
    if s.lower() in ("true", "1", "yes"):
        return True
    if s.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"{s!r}: expected true or false")


def parse_args():
    """Returns (arguments, model class, default configuration): --model decides which options
    the parser accepts, so that each model exposes exactly its own."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", required=True, choices=list(MODELS), help="model to train")
    model_name = pre.parse_known_args()[0].model
    cls, defaults = MODELS[model_name]

    p = argparse.ArgumentParser(parents=[pre], description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name (folder in --runs-dir)")
    p.add_argument("--ranking", type=Path, required=True,
                   help="ranking TSV (cpg_id, score, rank): its first --k CpGs are the panel")
    p.add_argument("--k", type=int, default=50_000, help="panel size")
    p.add_argument("--amp-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                   help="mixed precision on CUDA when the configuration enables it "
                        "(auto uses bf16 when the GPU supports it, to avoid fp16 NaNs)")
    p.add_argument("--workers", type=int, default=0,
                   help="DataLoader worker processes (0 = the main one; the samples are in RAM)")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    for section in ("model", "train"):                  # every default becomes an option
        for key, value in defaults[section].items():
            flag = f"--{key.replace('_', '-')}"
            if isinstance(value, bool):
                p.add_argument(flag, type=_bool, default=value, metavar="BOOL")
            elif isinstance(value, list):
                p.add_argument(flag, type=int, nargs="+", default=value)
            else:
                p.add_argument(flag, type=type(value), default=value)
    return p.parse_args(), cls, defaults


# --------------------------------------------------------------------------
# TRAINING PIECES
# --------------------------------------------------------------------------
def resolve_amp(enabled: bool, choice: str, dev: torch.device) -> tuple[torch.dtype | None, bool]:
    """(autocast dtype or None, whether a GradScaler is needed) from the configuration and
    --amp-dtype. fp16 needs the scaler, bf16 does not."""
    if not enabled or dev.type != "cuda" or choice == "fp32":
        return None, False
    if choice == "bf16" or (choice == "auto" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16, False
    return torch.float16, True


def lr_scale(step: int, total_steps: int, cfg: dict) -> float:
    """Multiplier of the learning rate: linear warmup, then cosine decay to 0 or a constant."""
    if cfg["warmup"] and step < cfg["warmup"]:
        return (step + 1) / cfg["warmup"]
    if not cfg["cosine"]:
        return 1.0
    t = (step - cfg["warmup"]) / max(1, total_steps - cfg["warmup"])
    return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def validate(model, loader: DataLoader, amp_dtype) -> tuple[float, float]:
    """z-MSE and beta RMSE over every measured target of the loader's split (the whole
    validation set): the z-MSE chooses the best checkpoint, the beta RMSE is the metric of
    the report (evaluate.py recomputes it on test, with the predictions clipped to [0, 1])."""
    was_training = model.training
    model.eval()
    ds = loader.dataset
    sdz = torch.as_tensor(ds.sdz[ds.target_idx], device=model.panel_idx.device)
    se_z, se_beta, n = 0.0, 0.0, 0.0
    for batch in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            err, count = model.errors(batch)
        se_z += float((err ** 2).sum())
        se_beta += float(((err * sdz) ** 2).sum())
        n += float(count)
    model.train(was_training)
    return se_z / max(n, 1), math.sqrt(se_beta / max(n, 1))


def train_epoch(model, loader, opt, scaler, cfg, step, total_steps, amp_dtype) -> tuple[float, int]:
    """One pass over the train split. Returns (mean MSE on the z-scores, step reached)."""
    model.train()
    total, n_batches = 0.0, 0
    for batch in loader:
        for group in opt.param_groups:
            group["lr"] = cfg["lr"] * lr_scale(step, total_steps, cfg)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = model.loss(batch)
        if not torch.isfinite(loss):
            print(f"  WARNING: non-finite loss at step {step}, batch skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg["clip_grad"]:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
        scaler.step(opt)
        scaler.update()
        total += float(loss.detach())
        n_batches += 1
        step += 1
    return total / max(n_batches, 1), step


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    args, cls, defaults = parse_args()
    model_cfg = {k: getattr(args, k) for k in defaults["model"]}
    train_cfg = {k: getattr(args, k) for k in defaults["train"]}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = resolve_amp(train_cfg["amp"], args.amp_dtype, dev)
    torch.manual_seed(SEED)
    run_dir = args.runs_dir / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    data = MethylationData.load(args.data_dir, splits=["train", "val"])
    panel = load_panel(data.cpg, args.ranking, args.k)
    train_ds = MethylationDataset(data, "train", panel)
    val_ds = MethylationDataset(data, "val", panel)
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch"], shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch"], num_workers=args.workers)

    model = cls(train_ds, **model_cfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    steps_per_epoch = len(train_loader)
    total_steps = train_cfg["epochs"] * steps_per_epoch
    print(f"device {dev} (precision {amp_dtype or 'fp32'}) | {model.name}: {n_par:,} parameters\n"
          f"panel {args.ranking.name} k={args.k}: {len(train_ds.panel_idx)} CpGs | "
          f"targets {len(train_ds.target_idx)} | train {len(train_ds)} val {len(val_ds)} | "
          f"{steps_per_epoch} steps per epoch", flush=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"model": args.model, "panel": f"tsv:{args.ranking}:{args.k}", "n_panel":
         len(train_ds.panel_idx), "n_targets": len(train_ds.target_idx), "n_parameters": n_par,
         "amp_dtype": str(amp_dtype), "model_cfg": model_cfg, "train_cfg": train_cfg}, indent=2))

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    epoch, step, best, best_epoch = 0, 0, float("inf"), 0
    last = run_dir / "last.pt"
    if last.exists():                                   # the cluster limits a job to 24 h
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if use_scaler and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        epoch, step, best, best_epoch = ck["epoch"], ck["step"], ck["best"], ck["best_epoch"]
        print(f"resumed from epoch {epoch} (best {best:.5f} at epoch {best_epoch})", flush=True)

    log = open(run_dir / "log.tsv", "a")
    if log.tell() == 0:
        log.write("epoch\ttrain_mse_z\tval_zmse\tval_beta_rmse\tseconds\n")
    t0 = time.time()
    while epoch < train_cfg["epochs"] and epoch - best_epoch < train_cfg["patience"]:
        epoch += 1
        torch.manual_seed(SEED + epoch)         # shuffle, dropout: the same also after a resume
        train_mse, step = train_epoch(model, train_loader, opt, scaler, train_cfg, step,
                                      total_steps, amp_dtype)
        val_zmse, val_beta = validate(model, val_loader, amp_dtype)
        seconds = time.time() - t0
        print(f"epoch {epoch:3d}  train mse(z) {train_mse:.5f}  val z-mse {val_zmse:.5f}  "
              f"val beta-rmse {val_beta:.5f}  ({seconds:.0f}s)", flush=True)
        log.write(f"{epoch}\t{train_mse:.5f}\t{val_zmse:.5f}\t{val_beta:.5f}\t{seconds:.0f}\n")
        log.flush()
        if val_zmse < best:
            best, best_epoch = val_zmse, epoch
            model.save(run_dir / "best.pt", epoch=epoch, val_zmse=val_zmse,
                       val_beta_rmse=val_beta)
        model.save(last, epoch=epoch, step=step, best=best, best_epoch=best_epoch,
                   opt=opt.state_dict(), scaler=scaler.state_dict() if use_scaler else None)
    log.close()
    if epoch < train_cfg["epochs"]:
        print(f"early stop: no improvement for {train_cfg['patience']} epochs")
    print(f"\nbest epoch {best_epoch}, validation z-MSE {best:.5f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
