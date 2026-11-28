"""What decision makers receive at an epoch boundary: Obs (placement planners) and CountObs (count controllers)."""
from __future__ import annotations

from dataclasses import dataclass, field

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
    usage: dict = None           # usage aggregates as delivered (see CountObs.usage); None before the first report
    moves_report: object = None  # upfsim.decisions.MoveReport of the previous epoch's moves


@dataclass
class CountObs:
    """What a count controller receives at an epoch boundary. Everything is measured or reported (in report mode,
    usage aggregates arrive d_u late); nothing is read from the plant's internal state.

    usage: t (now), t_obs (when the aggregates were measured; None before the first report), loc_s, loc_t ((L,)
    sessions and throughput per locality: what a forecaster fits), vs_ls, vs_lt ((V, S) session and throughput
    terms of the load per bundle and site: what MPC-J plans on)."""
    t: float                     # now (s)
    epoch: float                 # control epoch (s)
    load: np.ndarray             # (M,) epoch-mean UpfOI per UPF (with report error in report mode)
    carrying: np.ndarray         # (M,) bool: UPFs that carry sessions (serving, draining, evacuating)
    state: np.ndarray            # (M,) lifecycle state per UPF (constants OFF, BOOT, SERVE, DRAIN, EVAC)
    t_ready: np.ndarray          # (M,) when a booting UPF starts serving
    load_session: np.ndarray     # (M,) epoch-mean session term of the UpfOI
    load_max: np.ndarray         # (M,) epoch maximum of the UpfOI
    sessions: np.ndarray         # (M,) sessions per UPF now
    life: object                 # the lifecycle parameters (upfsim.lifecycle.Life)
    usage: dict = field(default_factory=dict)
