"""MLP imputer: panel z-scores + metadata -> hidden layers (ReLU, dropout) -> target CpGs.

A CpG not measured in a sample enters as 0, the train mean. The metadata are extra input columns:
age, age^2, age missing and the one-hot of every categorical field (code 0 = unknown is a level of
its own), standardised on the train split. Without standardising, one-hots (0/1) and age (about
0.5) would sit next to CpG z-scores of unit sd and the first layer would barely weigh them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import MethylationDataset
from imputer import Imputer


class MLPImputer(Imputer):
    """hidden: sizes of the hidden layers; dropout: after each hidden layer.

    For a new model, dataset must be the train split: the standardisation of the metadata is
    computed on it. It is stored in the checkpoint, so load() works with any split."""

    name = "mlp"

    def __init__(self, dataset: MethylationDataset, hidden: list[int], dropout: float,
                 meta_drop: float = 0.0):
        super().__init__(dataset, dict(hidden=list(hidden), dropout=dropout, meta_drop=meta_drop))
        self.n_cat = dict(dataset.n_cat)

        meta = {k: torch.as_tensor(v) for k, v in dataset.meta.items()}
        self.register_buffer("age_fill", torch.nanmean(meta["age"]))      # for an unknown age
        f = self.raw_meta_features(meta)
        sd = f.std(0, unbiased=False)
        self.register_buffer("meta_mean", f.mean(0))
        self.register_buffer("meta_sd", torch.where(sd < 1e-6, 1.0, sd))  # constant columns stay 0

        layers, n_in = [], len(self.panel_idx) + f.shape[1]
        for h in hidden:
            layers += [nn.Linear(n_in, h), nn.ReLU(), nn.Dropout(dropout)]
            n_in = h
        out = nn.Linear(n_in, len(self.target_idx))
        nn.init.zeros_(out.weight)          # starts from the train mean of each CpG (z = 0)
        nn.init.zeros_(out.bias)
        self.net = nn.Sequential(*layers, out)

    def raw_meta_features(self, meta: dict[str, torch.Tensor]) -> torch.Tensor:
        """Metadata as numeric columns (B, F), not standardised."""
        miss = torch.isnan(meta["age"])
        age = torch.where(miss, self.age_fill, meta["age"])
        one_hot = [F.one_hot(meta[k], n) for k, n in self.n_cat.items()]
        return torch.cat([torch.stack([age, age ** 2, miss], 1), *one_hot], 1).float()

    def forward(self, z_panel, meta):
        f = (self.raw_meta_features(meta) - self.meta_mean) / self.meta_sd
        return self.net(torch.cat([torch.nan_to_num(z_panel), f], 1))
