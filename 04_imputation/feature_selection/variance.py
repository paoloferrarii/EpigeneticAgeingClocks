"""variance_na20: the CpGs that vary most between the train samples."""
from __future__ import annotations

import numpy as np

from .common import TrainData


def rank_variance(data: TrainData, depth: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Highest train variance first (ties: fewest missing values). One rule at every depth."""
    cand = data.candidates
    var = data.sd.astype(np.float64) ** 2
    order = cand[np.lexsort((cand, data.na_frac[cand], -var[cand]))]
    return order, var[order]
