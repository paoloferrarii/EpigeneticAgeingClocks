"""Architecture B, MAE style: encoder on the visible CpGs, decoder on the whole 450K universe.

Input:  the visible CpGs (input set minus the hidden ones): value as z-score,
        plus metadata tokens: age and the categorical fields of n_cat (EWAS data: sex, smoking,
        disease, tissue); each can be [MASK] = unknown.
Output: every CpG of the universe: z-score -> beta.

Each CpG of the universe has one learned embedding (a table with one row per CpG): it tells
the model which CpG a token is, in the encoder and in the decoder. The genomic position is
used only to order the CpGs and build the groups.

Encoder:  tokens = embedding + value of the visible CpGs (hidden CpGs are not in the encoder;
          a visible CpG not measured in one sample gets the [MASK] value vector there).
Decoder:  sequence of all universe CpGs = encoder output for the visible ones,
          [MASK] for all the others (hidden, or outside the input set), + embedding.
          A linear head gives the z-score of every CpG.

Both use the same block:
    local self-attention inside groups of `group_size` consecutive CpGs (never across a
    chromosome; odd blocks use groups shifted by group_size / 2)
    -> group tokens (mean of each group) + metadata tokens: global self-attention
    -> each CpG cross-attends to the group tokens -> feed-forward
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_SMOKING = 6                  # default n_cat (old datasets): 0 = unknown + config.SMOKING
N_SEX = 3                      # 0 = unknown, male, female


# --------------------------------------------------------------------------
# GROUPS
# --------------------------------------------------------------------------
def group_layout(chrom: torch.Tensor, group_size: int, shift: int) -> dict:
    """Groups of consecutive tokens. chrom (n,) chromosome of each token, tokens sorted by
    (chromosome, position). shift = 0 (layout A) or group_size // 2 (layout B).
    Returns grp (n_groups, G) token indices (pad = n), valid (n_groups, G), inv (n,) position
    of each token in grp.flatten()."""
    n, g = chrom.numel(), group_size
    dev = chrom.device
    new = torch.ones(n, dtype=torch.bool, device=dev)
    new[1:] = chrom[1:] != chrom[:-1]
    seg = torch.cumsum(new.long(), 0) - 1                       # chromosome segment of token
    starts = torch.nonzero(new).squeeze(1)
    lengths = torch.diff(torch.cat([starts, starts.new_tensor([n])]))
    r = torch.arange(n, device=dev) - starts[seg] + shift       # rank inside the chromosome
    n_grp_seg = (lengths - 1 + shift) // g + 1
    offset = torch.cumsum(n_grp_seg, 0) - n_grp_seg
    tok_group = offset[seg] + r // g
    slot = r % g
    n_grp = int(n_grp_seg.sum())
    grp = torch.full((n_grp, g), n, dtype=torch.long, device=dev)
    grp[tok_group, slot] = torch.arange(n, device=dev)
    # with the shift, a chromosome shorter than group_size / 2 leaves an empty group: drop it
    keep = (grp < n).any(1)
    if not bool(keep.all()):
        remap = torch.cumsum(keep.long(), 0) - 1
        grp, tok_group = grp[keep], remap[tok_group]
    inv = tok_group * g + slot
    return {"grp": grp, "valid": grp < n, "inv": inv}


def two_layouts(chrom: torch.Tensor, group_size: int) -> tuple[dict, dict]:
    return group_layout(chrom, group_size, 0), group_layout(chrom, group_size, group_size // 2)


# --------------------------------------------------------------------------
# LAYERS
# --------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.p = heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def split(self, x):
        s, length, d = x.shape
        return x.view(s, length, self.h, d // self.h).transpose(1, 2)

    def forward(self, xq, xkv, mask=None):
        """xq (S, Lq, d), xkv (S, Lk, d), mask broadcastable to (S, 1, Lq, Lk), True = attend."""
        k, v = self.kv(xkv).chunk(2, dim=-1)
        o = F.scaled_dot_product_attention(
            self.split(self.q(xq)), self.split(k), self.split(v), attn_mask=mask,
            dropout_p=self.p if self.training else 0.0)
        s, _, lq, _ = o.shape
        return self.o(o.transpose(1, 2).reshape(s, lq, -1))


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mult * d), nn.GELU(),
                                 nn.Linear(mult * d, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Local attention in groups -> global attention (group tokens + metadata) -> back."""

    def __init__(self, d, heads, ff_mult, dropout):
        super().__init__()
        self.ln_local = nn.LayerNorm(d)
        self.local = Attention(d, heads, dropout)
        self.ff_local = FeedForward(d, ff_mult, dropout)
        self.summary = nn.Linear(d, d)
        self.ln_global = nn.LayerNorm(d)
        self.glob = Attention(d, heads, dropout)
        self.ff_global = FeedForward(d, ff_mult, dropout)
        self.ln_back = nn.LayerNorm(d)
        self.back = Attention(d, heads, dropout)
        self.ff_out = FeedForward(d, ff_mult, dropout)

    def forward(self, x, meta_tok, grp, valid, inv, grp_a, valid_a):
        """x (B, N, d); grp/valid/inv: layout of this block; grp_a/valid_a: layout A."""
        b, n, d = x.shape
        n_grp, g = grp.shape
        # local self-attention inside the groups of this block's layout
        xp = torch.cat([x, x.new_zeros(b, 1, d)], dim=1)
        h = self.ln_local(xp[:, grp]).reshape(b * n_grp, g, d)
        mask = valid[None, :, None, None, :].expand(b, -1, -1, -1, -1).reshape(b * n_grp, 1, 1, g)
        out = self.local(h, h, mask).reshape(b, n_grp * g, d)
        x = x + out[:, inv]
        x = x + self.ff_local(x)

        # group tokens (layout A) + metadata tokens: global self-attention
        xp = torch.cat([x, x.new_zeros(b, 1, d)], dim=1)
        w = valid_a[None, :, :, None].to(x.dtype)
        gs = (xp[:, grp_a] * w).sum(2) / w.sum(2)
        gt = torch.cat([self.summary(gs), meta_tok], dim=1)
        hg = self.ln_global(gt)
        gt = gt + self.glob(hg, hg)
        gt = gt + self.ff_global(gt)
        n_a = grp_a.shape[0]

        # each CpG cross-attends to the group tokens
        x = x + self.back(self.ln_back(x), gt[:, :n_a])
        x = x + self.ff_out(x)
        return x, gt[:, n_a:]


def run_blocks(blocks, x, meta_tok, lay_a, lay_b, use_checkpoint):
    for i, blk in enumerate(blocks):
        lay = lay_a if i % 2 == 0 else lay_b
        args = (x, meta_tok, lay["grp"], lay["valid"], lay["inv"], lay_a["grp"], lay_a["valid"])
        if use_checkpoint:
            x, meta_tok = checkpoint(blk, *args, use_reentrant=False)
        else:
            x, meta_tok = blk(*args)
    return x, meta_tok


# --------------------------------------------------------------------------
# MODEL
# --------------------------------------------------------------------------
class CpGImputer(nn.Module):
    def __init__(self, cpg: pd.DataFrame, in_mask: np.ndarray, mean: np.ndarray, sdz: np.ndarray,
                 d=64, heads=4, layers=3, dec_layers=1, group_size=128, ff_mult=2, dropout=0.1,
                 grad_checkpoint=True, n_cat: dict | None = None):
        super().__init__()
        # categorical metadata: field -> number of codes (0 = unknown / [MASK])
        n_cat = dict(n_cat or {"sex": N_SEX, "smoking": N_SMOKING})
        self.cfg = dict(d=d, heads=heads, layers=layers, dec_layers=dec_layers,
                        group_size=group_size, ff_mult=ff_mult, dropout=dropout, n_cat=n_cat)
        self.group_size = group_size
        self.grad_checkpoint = grad_checkpoint
        self.n_in = int(np.asarray(in_mask).sum())
        buf = lambda name, arr: self.register_buffer(name, torch.tensor(np.asarray(arr)), persistent=False)  # noqa: E731
        buf("chrom", cpg["chrom_idx"].to_numpy(np.int64))       # universe sorted by (chrom, pos)
        buf("in_mask", np.asarray(in_mask, dtype=bool))
        buf("mean", mean.astype(np.float32))
        buf("sdz", sdz.astype(np.float32))
        self._dec_layout = None

        self.cpg_emb = nn.Embedding(len(cpg), d)                  # one learned token per CpG
        self.val_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.mask_val = nn.Parameter(torch.zeros(d))             # visible but not measured
        self.age_proj = nn.Linear(1, d)
        self.age_mask = nn.Parameter(torch.zeros(d))
        self.cat_emb = nn.ModuleDict({k: nn.Embedding(n, d) for k, n in n_cat.items()})
        self.meta_type = nn.Parameter(torch.zeros(1 + len(n_cat), d))    # age + categorical
        self.encoder = nn.ModuleList([Block(d, heads, ff_mult, dropout) for _ in range(layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.enc_to_dec = nn.Linear(d, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))             # decoder [MASK]
        self.decoder = nn.ModuleList([Block(d, heads, ff_mult, dropout) for _ in range(dec_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        for p in (self.mask_val, self.age_mask, self.meta_type, self.mask_tok):
            nn.init.normal_(p, std=0.02)
        nn.init.normal_(self.cpg_emb.weight, std=0.02)

    def visible_idx(self, hidden: torch.Tensor) -> torch.Tensor:
        """Universe indices of the encoder tokens: input set minus hidden (shared by the batch)."""
        return torch.nonzero(self.in_mask & ~hidden).squeeze(1)

    def meta_tokens(self, meta: dict):
        age = meta["age"]
        known = ~torch.isnan(age)
        age_tok = torch.where(known[:, None], self.age_proj(torch.nan_to_num(age)[:, None]),
                              self.age_mask.expand(age.shape[0], -1))
        cat = []
        for k, emb in self.cat_emb.items():     # field missing from meta -> code 0 (unknown)
            codes = meta.get(k)
            if codes is None:
                codes = torch.zeros(age.shape[0], dtype=torch.long, device=age.device)
            cat.append(emb(codes))
        toks = torch.stack([age_tok, *cat], 1)
        return toks + self.meta_type

    def forward(self, z_vis, vis_idx, meta):
        """z_vis (B, V) z-scores of the visible CpGs vis_idx (V,), NaN = not measured in that
        sample. Returns predicted z-scores of every universe CpG (B, U)."""
        ckpt = self.grad_checkpoint and self.training
        b = z_vis.shape[0]

        # encoder
        measured = ~torch.isnan(z_vis)
        zc = torch.nan_to_num(z_vis).clamp(-10, 10)[..., None]
        val = torch.where(measured[..., None], self.val_proj(zc), self.mask_val)
        x = self.cpg_emb(vis_idx)[None] + val
        meta_tok = self.meta_tokens(meta).to(x.dtype)
        lay_a, lay_b = two_layouts(self.chrom[vis_idx], self.group_size)
        x, meta_tok = run_blocks(self.encoder, x, meta_tok, lay_a, lay_b, ckpt)
        enc = self.enc_to_dec(self.enc_norm(x))

        # decoder: whole universe, encoder output at the visible CpGs, [MASK] elsewhere
        n_u, d = self.cpg_emb.num_embeddings, enc.shape[-1]
        y = self.mask_tok.to(enc.dtype).expand(b, n_u, d).clone()
        y[:, vis_idx] = enc
        y = y + self.cpg_emb.weight[None].to(y.dtype)
        if self._dec_layout is None or self._dec_layout[0]["grp"].device != y.device:
            self._dec_layout = two_layouts(self.chrom, self.group_size)
        dec_a, dec_b = self._dec_layout
        y, _ = run_blocks(self.decoder, y, meta_tok, dec_a, dec_b, ckpt)
        return self.head(y).squeeze(-1)


# --------------------------------------------------------------------------
# SAVE / LOAD / INFERENCE
# --------------------------------------------------------------------------
def save_checkpoint(path, model, input_set_name, extra: dict):
    torch.save({"model": model.state_dict(), "cfg": model.cfg, "input_set": input_set_name,
                **extra}, path)


def load_model(path, cpg, in_mask, mean, sdz, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = CpGImputer(cpg, in_mask, mean, sdz, **ck["cfg"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def meta_to_torch(meta: dict, device, use_meta=True) -> dict:
    """age -> float tensor (NaN = unknown), every other field -> long codes (0 = unknown).
    use_meta=False hides every field."""
    out = {k: torch.as_tensor(v, dtype=torch.float32 if k == "age" else torch.long, device=device)
           for k, v in meta.items()}
    if not use_meta:
        out = {k: torch.full_like(v, math.nan) if k == "age" else torch.zeros_like(v)
               for k, v in out.items()}
    return out


@torch.no_grad()
def reconstruct(model: CpGImputer, x: np.ndarray, hidden: np.ndarray, meta: dict,
                q_idx: np.ndarray, batch=4, use_meta=True) -> np.ndarray:
    """Betas of CpGs q_idx for samples x (n, U betas, NaN = not measured), with CpGs `hidden`
    (bool over the universe) removed from the input. Returns (n, len(q_idx)) float32."""
    dev = model.mean.device
    model.eval()
    vis_idx = model.visible_idx(torch.as_tensor(hidden, device=dev))
    vis_np = vis_idx.cpu().numpy()
    q = torch.as_tensor(q_idx, dtype=torch.long, device=dev)
    out = np.empty((len(x), len(q_idx)), dtype=np.float32)
    for a in range(0, len(x), batch):
        xb = torch.as_tensor(x[a:a + batch][:, vis_np].astype(np.float32), device=dev)
        z_vis = (xb - model.mean[vis_idx]) / model.sdz[vis_idx]
        m = meta_to_torch({k: v[a:a + batch] for k, v in meta.items()}, dev, use_meta)
        # bf16 only with native hardware support (compute capability >= 8: A100, L40S, H100).
        # On a V100 is_bf16_supported() can be True through emulation, and bf16 there makes
        # attention fall back to the full score matrix (110 GiB in the decoder).
        native_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
        amp_dt = torch.bfloat16 if native_bf16 else torch.float16
        with torch.autocast(device_type=dev.type, dtype=amp_dt, enabled=dev.type == "cuda"):
            z = model(z_vis, vis_idx, m)[:, q].float()
        beta = (z * model.sdz[q] + model.mean[q]).clamp(0, 1)
        out[a:a + len(xb)] = beta.cpu().numpy()
    return out
