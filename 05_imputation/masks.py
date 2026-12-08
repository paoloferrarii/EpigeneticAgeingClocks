"""Which CpGs are hidden: evaluation scenarios (fixed, whole CpGs) and random training masks.

A hidden CpG is removed from the input and has to be reconstructed. Scenarios:
    epic       the 450K CpGs that are not on the EPIC array
    27k        the 450K CpGs that are not on the 27K array
    randomP    P% of the universe, chosen at random (seeded): e.g. random10, random40
The same scenario hides the same CpGs in every evaluated sample (like a platform does).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def scenario_hidden(name: str, cpg: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Boolean mask over the universe: True = hidden in every evaluated sample."""
    if name == "epic":
        return ~cpg["on_epic"].to_numpy(bool)
    if name == "27k":
        return ~cpg["on_27k"].to_numpy(bool)
    m = re.fullmatch(r"random(\d+)", name)
    if m:
        frac = int(m.group(1)) / 100
        rng = np.random.default_rng([seed, int(m.group(1))])
        hidden = np.zeros(len(cpg), bool)
        hidden[rng.choice(len(cpg), size=int(round(frac * len(cpg))), replace=False)] = True
        return hidden
    raise ValueError(f"unknown scenario {name!r}")


def train_hidden(batch: int, on_epic, on_27k, cfg: dict, generator=None):
    """Random hidden masks for one training batch (torch, on the device of on_epic).

    Each sample gets one pattern: EPIC gap (p_epic), 27K gap (p_27k), otherwise a random
    fraction of CpGs drawn uniformly in [frac_min, frac_max].
    """
    import torch

    n = on_epic.numel()
    dev = on_epic.device
    u = torch.rand(batch, device=dev, generator=generator)
    frac = cfg["frac_min"] + (cfg["frac_max"] - cfg["frac_min"]) * torch.rand(
        batch, 1, device=dev, generator=generator)
    hidden = torch.rand(batch, n, device=dev, generator=generator) < frac
    is_epic = u < cfg["p_epic"]
    is_27k = (u >= cfg["p_epic"]) & (u < cfg["p_epic"] + cfg["p_27k"])
    hidden[is_epic] = ~on_epic
    hidden[is_27k] = ~on_27k
    return hidden
