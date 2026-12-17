"""Common interface of the trained imputers (mlp.MLPImputer, transformer.TransformerImputer).

An imputer reads the batches of dataset.MethylationDataset and predicts the z-scores of its
target CpGs from the panel and the metadata. Each model implements only __init__ and forward;
train.py and evaluate.py use the methods below, without knowing which model they have:

    loss(batch)           mean squared error (z-scores) over the measured targets, for training
    errors(batch)         the single errors, to average them over several batches (validation)
    predict(loader)       predictions for a whole split, as a numpy array
    save(path) / load(path, dataset)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MethylationDataset


class Imputer(nn.Module):
    """Base class. Subclasses set `name`, call super().__init__(dataset, cfg) with the arguments
    needed to build them again, and implement forward."""

    name: str

    def __init__(self, dataset: MethylationDataset, cfg: dict):
        """cfg: arguments of the subclass, stored in the checkpoint; meta_drop is the probability
        of hiding each metadata field of a training sample."""
        super().__init__()
        self.cfg = cfg
        self.meta_drop = cfg["meta_drop"]
        # positions in the universe of the input and output CpGs: they come from the dataset
        self.register_buffer("panel_idx", torch.as_tensor(dataset.panel_idx), persistent=False)
        self.register_buffer("target_idx", torch.as_tensor(dataset.target_idx), persistent=False)

    def forward(self, z_panel: torch.Tensor, meta: dict[str, torch.Tensor]) -> torch.Tensor:
        """z_panel (B, K) and meta as in MethylationDataset, NaN / code 0 = unknown.
        Returns the predicted z-scores of the targets (B, T)."""
        raise NotImplementedError

    # ----------------------------------------------------------------------
    # training
    # ----------------------------------------------------------------------
    def errors(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted minus true z-scores of a batch (B, T), 0 where the target is not measured,
        and the number of measured targets."""
        dev = self.panel_idx.device
        meta = {k: v.to(dev) for k, v in batch["meta"].items()}
        if self.training and self.meta_drop > 0:
            meta = self._drop_meta(meta)
        target = batch["target"].to(dev)
        measured = ~torch.isnan(target)
        pred = self(batch["z_panel"].to(dev), meta).float()
        return (pred - torch.nan_to_num(target)) * measured, measured.sum()

    def loss(self, batch: dict) -> torch.Tensor:
        """Mean squared error over the measured targets of a batch."""
        err, n = self.errors(batch)
        return (err ** 2).sum() / n.clamp(min=1)

    def _drop_meta(self, meta: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Hides each field of each sample independently, with probability meta_drop."""
        out = {}
        for k, v in meta.items():
            hide = torch.rand(len(v), device=v.device) < self.meta_drop
            out[k] = v.masked_fill(hide, math.nan if k == "age" else 0)
        return out

    # ----------------------------------------------------------------------
    # prediction
    # ----------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, loader: DataLoader, amp_dtype: torch.dtype | None = None) -> np.ndarray:
        """Predicted z-scores (samples x targets, float32), in the order of the loader: use
        shuffle=False. amp_dtype: mixed precision on the GPU (None = full precision)."""
        dev = self.panel_idx.device
        was_training = self.training
        self.eval()
        out = np.empty((len(loader.dataset), len(self.target_idx)), np.float32)
        a = 0
        for batch in loader:
            meta = {k: v.to(dev) for k, v in batch["meta"].items()}
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = self(batch["z_panel"].to(dev), meta)
            out[a:a + len(pred)] = pred.float().cpu().numpy()
            a += len(pred)
        self.train(was_training)
        return out

    # ----------------------------------------------------------------------
    # checkpoints
    # ----------------------------------------------------------------------
    def save(self, path: str | Path, **extra) -> None:
        """Weights, configuration and panel; extra: anything else to store (step, optimizer...)."""
        torch.save({"name": self.name, "model": self.state_dict(), "cfg": self.cfg,
                    "panel_idx": self.panel_idx.cpu(), **extra}, path)

    @classmethod
    def load(cls, path: str | Path, dataset: MethylationDataset, device="cpu") -> Imputer:
        """Model of a checkpoint, in eval mode. dataset must have the panel it was trained with."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("name", cls.name) != cls.name:
            raise ValueError(f"{path} is a {ck['name']} checkpoint, not {cls.name}")
        if "panel_idx" in ck and not np.array_equal(ck["panel_idx"].numpy(), dataset.panel_idx):
            raise ValueError(f"{path} was trained with a different panel")
        # the first transformer checkpoints also have n_cat in cfg: it now comes from the dataset
        model = cls(dataset, **{k: v for k, v in ck["cfg"].items() if k != "n_cat"})
        model.load_state_dict(ck["model"])
        return model.to(device).eval()
