"""What decision makers return: plain data objects, read by the network (the SMFs, the migration executor, the
lifecycle procedure). A controller never acts on the plant itself.

    Move              a request to move `count` sessions of one bundle from one site to another (or within a site)
    PlacementAdvice   where new sessions go (weights) and which existing sessions to move (moves)
    CountDecision     the serving UPFs wanted per site
    Decision          what one controller returns at an epoch boundary: placement advice, a count decision, or both
    MoveReport        what the executor did with the last epoch's moves (handed back to the placement planner)

A placement planner and a count controller both return a Decision; one object may play both roles (MPC-J does: its
decision carries counts and site weights). Interfaces S2 (weights), S6 (counts) and I1 (relocation requests) of
upfsim.interfaces.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Move:
    bundle: int                        # session bundle (locality, session type)
    src_site: int
    dst_site: int                      # == src_site: a move within the site (rebalancing)
    count: int                         # sessions to move
    heaviness: int | None = None       # only sessions reported as this heaviness type; None: any (drawn blind)
    src_upf: int | None = None         # None: the executor picks (the site's UPFs holding the bundle, by excess load)
    dst_upf: int | None = None         # None: the executor picks (eligible serving UPFs, by headroom)


@dataclass
class PlacementAdvice:
    """Every field is optional; a field left None keeps the previous advice (weights, bias) or requests nothing
    (moves). Weights are fractions of a bundle's new sessions, valid until the next advice, executed by the SMF's
    selection rule."""
    site_weights: np.ndarray = None    # (V, S) split of each bundle's arrivals over sites (rows sum to 1)
    upf_weights: np.ndarray = None     # (V, M) split over UPFs (overall, when site_weights is None)
    load_bias: np.ndarray = None       # (M,) offset added to the SMF's load score (UpfOI points)
    class_site_weights: np.ndarray = None   # (C, B, S) full-information split per hidden class and lifetime branch
    #                                         (an oracle's replay only: no SMF can see either; see Placer.place_by_class)
    moves: list = None                 # [Move]


@dataclass
class CountDecision:
    serving: dict = field(default_factory=dict)   # {site: serving UPFs wanted}; a site not listed: no request


@dataclass
class Decision:
    placement: PlacementAdvice = None
    counts: CountDecision = None


@dataclass
class MoveReport:
    requested: int = 0                 # sessions the moves asked for
    executed: int = 0                  # sessions moved (after rate limits and eligibility)
    cross_site: int = 0                # of which across sites


def moves_from_delta(d, w):
    """Pinned moves equivalent to a change d (C, M) of the hidden-class counts per UPF (sources d < 0, receivers
    d > 0, conserved per hidden class): per hidden class, sources are paired with receivers at the same site first.
    delta_from_moves inverts it exactly."""
    KH = int(w.C // w.V)
    out = []
    for c in np.flatnonzero((d != 0).any(1)):
        row = d[c]
        if row.sum() != 0:
            raise ValueError(f"the change of hidden class {c} is not conserved ({int(row.sum())})")
        src = {int(j): int(-row[j]) for j in np.flatnonzero(row < 0)}
        dst = {int(k): int(row[k]) for k in np.flatnonzero(row > 0)}
        v, u = int(w.bundle[c]), int(c % KH)
        for same in (True, False):
            for j in list(src):
                for k in list(dst):
                    if src.get(j, 0) <= 0 or dst.get(k, 0) <= 0 or (w.upf_site[j] == w.upf_site[k]) != same:
                        continue
                    q = min(src[j], dst[k]); src[j] -= q; dst[k] -= q
                    out.append(Move(v, int(w.upf_site[j]), int(w.upf_site[k]), q, u, j, k))
    return out


def delta_from_moves(moves, w):
    """(C, M) change of the counts that pinned moves (src_upf, dst_upf and heaviness given) request."""
    KH = int(w.C // w.V)
    d = np.zeros((w.C, w.M), np.int64)
    for m in moves:
        c = m.bundle * KH + m.heaviness
        d[c, m.src_upf] -= m.count; d[c, m.dst_upf] += m.count
    return d


def is_pinned(m):
    return m.heaviness is not None and m.src_upf is not None and m.dst_upf is not None
