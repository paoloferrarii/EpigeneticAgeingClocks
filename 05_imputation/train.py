#!/usr/bin/env python3
"""Train the CpG imputer (architecture B, MAE style, model.py) on the train split of the EWAS
blood data (data.load_ewas_data: build_ewas.py + make_split.py).

Each step: B random train samples and ONE random hidden mask shared by the batch (EPIC gap /
27K gap / random fraction, masks.train_hidden); the hidden masks are used only with input set
"all": with a subset (e.g. top50k) the whole subset is always visible. The visible CpGs (input set minus hidden) go
into the encoder; the decoder predicts every CpG of the universe. Loss: MSE on z-scores over
the CpGs that are measured and were not visible (hidden ones and those outside the input set).
Metadata fields are hidden at random (meta_drop), so one model works with and without metadata.

Validation (split "val", fixed masks): z-MSE and beta RMSE on the same CpGs as the loss. The
best and the last checkpoints are kept in RUNS_DIR/<run>/; a run restarts from last.pt.

Usage (GPU node):
    python 05_imputation/train.py --run b_all --input-set all
    python 05_imputation/train.py --run b_top150k --input-set top150k
    python 05_imputation/train.py --run bench --input-set all --bench     # memory / speed
    python 05_imputation/train.py --run nometa --input-set all --meta-drop 1.0
Any key of config.MODEL / config.TRAIN / config.TRAIN_MASKS can be overridden, e.g.
--batch 2, or the masking probabilities --p-epic 0.3 --p-27k 0.1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EWAS_BLOOD, MODEL, RUNS_DIR, SEED, TRAIN, TRAIN_MASKS  # noqa: E402
from data import input_set, load_ewas_data  # noqa: E402
from masks import train_hidden  # noqa: E402
from model import CpGImputer, meta_to_torch, save_checkpoint, two_layouts  # noqa: E402

N_VAL = 64   # validation samples scored at each evaluation


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name (folder in RUNS_DIR)")
    p.add_argument("--input-set", default="all")
    p.add_argument("--feature-ranking", type=Path, default=None,
                   help="ranking TSV (cpg_id, score, rank); overrides --input-set using --top-k")
    p.add_argument("--top-k", type=int, default=50_000, help="CpGs taken from --feature-ranking")
    p.add_argument("--amp-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                   help="autocast dtype on CUDA (auto uses bf16 when supported to avoid fp16 NaNs)")
    p.add_argument("--data-dir", type=Path, default=EWAS_BLOOD)
    p.add_argument("--bench", action="store_true", help="20 steps, print time and memory, exit")
    p.add_argument("--no-checkpointing", action="store_true")
    for k, v in {**MODEL, **TRAIN, **TRAIN_MASKS}.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    return p.parse_args()


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


class Batcher:
    """Turns sample rows into (visible z-scores, visible indices, meta, targets, loss mask)."""

    def __init__(self, data, model, cfg, device, use_masks=True):
        self.data, self.cfg, self.dev, self.model = data, cfg, device, model
        self.use_masks = use_masks       # False: the encoder always sees the whole input set
        self.mean = torch.as_tensor(data.mean, device=device)
        self.sdz = torch.as_tensor(data.sdz, device=device)
        self.on_epic = torch.as_tensor(data.cpg["on_epic"].to_numpy(bool), device=device)
        self.on_27k = torch.as_tensor(data.cpg["on_27k"].to_numpy(bool), device=device)

    def make(self, rows, generator=None, meta_drop=None):
        cfg = self.cfg
        x = torch.as_tensor(self.data.X[rows].astype(np.float32), device=self.dev)
        z = (x - self.mean) / self.sdz                               # NaN = not measured
        if self.use_masks:
            masks = {k: cfg[k] for k in TRAIN_MASKS}
            hidden = train_hidden(1, self.on_epic, self.on_27k, masks, generator)[0]
        else:
            hidden = torch.zeros_like(self.on_epic)
        vis_idx = self.model.visible_idx(hidden)
        z_vis = z[:, vis_idx]
        visible = torch.zeros_like(hidden)
        visible[vis_idx] = True
        loss_mask = ~torch.isnan(z) & ~visible[None]                 # measured, not visible
        target = torch.nan_to_num(z)

        b = len(rows)
        meta = meta_to_torch(self.data.meta(rows), self.dev)
        drop = cfg["meta_drop"] if meta_drop is None else meta_drop
        if drop > 0:
            r = torch.rand(len(meta), b, device=self.dev, generator=generator)
            for i, k in enumerate(sorted(meta)):          # each field hidden independently
                meta[k] = meta[k].masked_fill(r[i] < drop, math.nan if k == "age" else 0)
        return z_vis, vis_idx, meta, target, loss_mask


def masked_se(pred, target, loss_mask):
    """Sum of squared errors over loss_mask and its count."""
    m = loss_mask.float()
    return (((pred.float() - target) ** 2) * m).sum(), m.sum()


def _resolve_amp(amp_dtype: str, dev: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Returns (autocast_enabled, autocast_dtype, use_grad_scaler)."""
    if dev.type != "cuda" or amp_dtype == "fp32":
        return False, torch.float32, False
    if amp_dtype == "bf16" or (amp_dtype == "auto" and torch.cuda.is_bf16_supported()):
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def validate(model, batcher, val_rows, cfg, amp_enabled=True, amp_dtype=torch.float16):
    model.eval()
    g = torch.Generator(device=batcher.dev).manual_seed(SEED)
    se_z, se_b, n = 0.0, 0.0, 0.0
    for a in range(0, len(val_rows), cfg["batch"]):
        z_vis, vis_idx, meta, target, lm = batcher.make(val_rows[a:a + cfg["batch"]], g, meta_drop=0.0)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            pred = model(z_vis, vis_idx, meta).float()
        se, cnt = masked_se(pred, target, lm)
        se_z += float(se)
        se_b += float((((pred - target) * batcher.sdz) ** 2 * lm.float()).sum())
        n += float(cnt)
    model.train()
    return se_z / max(n, 1), math.sqrt(se_b / max(n, 1))


def main():
    args = parse_args()
    cfg = {k: getattr(args, k) for k in {**MODEL, **TRAIN, **TRAIN_MASKS}}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = _resolve_amp(args.amp_dtype, dev)
    input_spec = (
        f"tsv:{args.feature_ranking}:{args.top_k}"
        if args.feature_ranking is not None else args.input_set
    )
    torch.manual_seed(SEED)
    run_dir = RUNS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    data = load_ewas_data(args.data_dir, splits=["train", "val"])
    in_mask = input_set(data.cpg, input_spec)
    model = CpGImputer(data.cpg, in_mask, data.mean, data.sdz,
                       grad_checkpoint=not args.no_checkpointing, n_cat=data.n_cat,
                       **{k: cfg[k] for k in MODEL}).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    train_rows, val_rows = data.rows("train"), data.rows("val")[:N_VAL]
    n_groups = two_layouts(model.chrom[model.in_mask], cfg["group_size"])[0]["grp"].shape[0]
    print(f"device {dev} (amp {amp_dtype if amp_enabled else 'fp32'}) | input set {input_spec}: "
          f"{model.n_in} CpGs ({n_groups} groups) | universe {len(data.cpg)} | params {n_par:,} | "
          f"train {len(train_rows)} val {len(val_rows)}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step, best = 0, float("inf")
    last = run_dir / "last.pt"
    if last.exists() and not args.bench:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if use_scaler and "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from step {step}")
    (run_dir / "config.json").write_text(json.dumps(
        {"input_set": input_spec, "n_in": model.n_in, "hidden_masks": input_spec == "all",
         "amp_dtype": str(amp_dtype), **cfg}, indent=2))

    # hidden masks only when the input set is the whole universe; with a subset (e.g. top50k)
    # the task is "given the subset, reconstruct the rest" and the subset is always visible
    use_masks = input_spec == "all"
    batcher = Batcher(data, model, cfg, dev, use_masks=use_masks)
    rng = np.random.default_rng([SEED, step])
    log = open(run_dir / "log.tsv", "a")
    model.train()
    n_steps = step + 20 if args.bench else cfg["steps"]
    t0 = time.time()
    while step < n_steps:
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        rows = rng.choice(train_rows, size=cfg["batch"], replace=False)
        z_vis, vis_idx, meta, target, lm = batcher.make(rows)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            pred = model(z_vis, vis_idx, meta)
        se, cnt = masked_se(pred, target, lm)
        loss = se / cnt.clamp(min=1)
        if not torch.isfinite(loss):
            print(f"WARNING: non-finite loss at step {step}, skipping optimizer step", flush=True)
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        opt.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        step += 1

        if args.bench and step == n_steps - 10:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        if step % 50 == 0 and not args.bench:
            print(f"step {step} loss {loss.item():.4f} lr {lr_at(step, cfg):.2e} "
                  f"{(time.time() - t0) / 50:.2f}s/step", flush=True)
            t0 = time.time()
        if not args.bench and (step % cfg["eval_every"] == 0 or step == n_steps):
            vz, vb = validate(model, batcher, val_rows, cfg, amp_enabled, amp_dtype)
            print(f"  val z-mse {vz:.4f} beta-rmse {vb:.4f}", flush=True)
            log.write(f"{step}\t{loss.item():.5f}\t{vz:.5f}\t{vb:.5f}\n")
            log.flush()
            if vz < best:
                best = vz
                save_checkpoint(run_dir / "best.pt", model, input_spec, {"step": step, "val": vz})
        if not args.bench and (step % cfg["ckpt_every"] == 0 or step == n_steps):
            save_checkpoint(last, model, input_spec, {
                "step": step, "best": best, "opt": opt.state_dict(), "scaler": scaler.state_dict()})

    if args.bench:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
        per = (time.time() - t0) / 10
        print(f"BENCH {per:.3f} s/step | peak GPU memory {mem:.1f} GiB | "
              f"{cfg['steps']} steps would take {per * cfg['steps'] / 3600:.1f} h")
    log.close()


if __name__ == "__main__":
    main()
