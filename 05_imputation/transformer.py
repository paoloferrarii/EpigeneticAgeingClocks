"""Grouped-attention transformer: encoder on the panel CpGs, decoder on the whole 450K universe.

Input:  the panel CpGs (z-scores) and one token per metadata field (age, sex, smoking, disease,
        tissue); an unknown field has its own learned token.
Output: z-scores of the target CpGs.

Each CpG of the universe has one learned embedding (a table with one row per CpG): it tells
the model which CpG a token is, in the encoder and in the decoder. The genomic position is
used only to order the CpGs and build the groups.

Encoder:  tokens = embedding + value of the panel CpGs (a CpG not measured in one sample gets
          the [MASK] value vector there).
Decoder:  sequence of all universe CpGs = encoder output for the panel, [MASK] for all the
          others, + embedding. A linear head gives the z-score of each target.

Both use the same block:
    local self-attention inside groups of `group_size` consecutive CpGs (never across a
    chromosome; odd blocks use groups shifted by group_size / 2)
    -> group tokens (mean of each group) + metadata tokens: global self-attention
    -> each CpG cross-attends to the group tokens -> feed-forward
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dataset import MethylationDataset
from imputer import Imputer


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
    """Layout A (even blocks) and layout B (odd blocks, shifted by half a group)."""
    return group_layout(chrom, group_size, 0), group_layout(chrom, group_size, group_size // 2)


# --------------------------------------------------------------------------
# LAYERS
# --------------------------------------------------------------------------
class Attention(nn.Module):
    """Multi-head attention."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.p = heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def split(self, x):
        """(S, L, d) -> (S, heads, L, d / heads)."""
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
    """LayerNorm and two linear layers."""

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
    """Applies the blocks in order, alternating the two layouts."""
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
class TransformerImputer(Imputer):
    """d: token width; layers / dec_layers: encoder / decoder blocks; group_size: CpGs per group;
    grad_checkpoint: recompute the activations in the backward pass, to save GPU memory."""

    name = "transformer"

    def __init__(self, dataset: MethylationDataset, d: int, heads: int, layers: int,
                 dec_layers: int, group_size: int, ff_mult: int, dropout: float,
                 meta_drop: float = 0.3, grad_checkpoint: bool = True):
        super().__init__(dataset, dict(
            d=d, heads=heads, layers=layers, dec_layers=dec_layers, group_size=group_size,
            ff_mult=ff_mult, dropout=dropout, meta_drop=meta_drop, grad_checkpoint=grad_checkpoint))
        self.group_size = group_size
        self.grad_checkpoint = grad_checkpoint
        # chromosome of each CpG; the universe is sorted by (chromosome, position)
        self.register_buffer("chrom", torch.as_tensor(dataset.chrom), persistent=False)
        self._layouts = None

        n_cat = dataset.n_cat                                    # field -> number of codes
        self.cpg_emb = nn.Embedding(len(self.chrom), d)          # one learned token per CpG
        self.val_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.mask_val = nn.Parameter(torch.zeros(d))             # in the panel but not measured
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

    def layouts(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        """Groups of the encoder (panel) and of the decoder (universe), built at the first call."""
        if self._layouts is None or self._layouts[0][0]["grp"].device != self.chrom.device:
            self._layouts = (two_layouts(self.chrom[self.panel_idx], self.group_size),
                             two_layouts(self.chrom, self.group_size))
        return self._layouts

    def meta_tokens(self, meta: dict[str, torch.Tensor]) -> torch.Tensor:
        """One token per metadata field (B, 1 + n_fields, d)."""
        age = meta["age"]
        known = ~torch.isnan(age)
        age_tok = torch.where(known[:, None], self.age_proj(torch.nan_to_num(age)[:, None]),
                              self.age_mask.expand(len(age), -1))
        cat_tok = [emb(meta[k]) for k, emb in self.cat_emb.items()]
        return torch.stack([age_tok, *cat_tok], 1) + self.meta_type

    def forward(self, z_panel, meta):
        ckpt = self.grad_checkpoint and self.training
        enc_layouts, dec_layouts = self.layouts()

        # encoder
        measured = ~torch.isnan(z_panel)
        z = torch.nan_to_num(z_panel).clamp(-10, 10)[..., None]
        val = torch.where(measured[..., None], self.val_proj(z), self.mask_val)
        x = self.cpg_emb(self.panel_idx)[None] + val
        meta_tok = self.meta_tokens(meta).to(x.dtype)
        x, meta_tok = run_blocks(self.encoder, x, meta_tok, *enc_layouts, ckpt)
        enc = self.enc_to_dec(self.enc_norm(x))

        # decoder: whole universe, encoder output at the panel CpGs, [MASK] elsewhere
        n_u, d = self.cpg_emb.weight.shape
        y = self.mask_tok.to(enc.dtype).expand(len(enc), n_u, d).clone()
        y[:, self.panel_idx] = enc
        y = y + self.cpg_emb.weight[None].to(y.dtype)
        y, _ = run_blocks(self.decoder, y, meta_tok, *dec_layouts, ckpt)
        return self.head(y[:, self.target_idx]).squeeze(-1)
