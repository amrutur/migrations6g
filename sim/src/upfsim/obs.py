"""What a planner receives at an epoch boundary."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Obs:
    """What tier 1 receives at an epoch boundary (all measured, nothing oracle)."""
    t: float
    n: np.ndarray                # (C, M) session counts now
    m_hat: np.ndarray            # (C,) estimated mean per-session rate (last epoch)
    v_hat: np.ndarray            # (C,) estimated per-session rate variance (last epoch)
    arr_hat: np.ndarray          # (V,) forecast arrivals over the next epoch, per visible class
    load_mean: np.ndarray        # (M,) measured mean UpfOI last epoch
    load_sd: np.ndarray          # (M,) measured std of UpfOI last epoch
    on: np.ndarray               # (M,) active UPFs
