"""Advisory interface and the SMF network function that executes it.

An advisory controller (placement planner, count controller, or both) never selects UPFs itself. Each epoch it
may emit an `Advisory`; the SMFs apply it with one standard selection rule. This mirrors the decision owners of
a 3GPP network (paper2 Table I): the SMF selects the anchor UPF using weights, priorities and load (TS 23.501
6.3.3); a planner can only influence those levers, plus request migrations (proposed interface I1).

Standard SMF rule, per new-session chunk of visible class v at SMF k, over eligible serving UPFs j:
    s_j = load score: the SMF's view of UPF j (UpfOI) + advisory bias_j;  with score "absolute_headroom",
          s_j = 100 - (100 - view_j - bias_j) * cap_j / cap_min   (prefers the UPF with the most spare capacity)
    with target shares w[v, j]:  D[k, v, j] += size * w[v, j] (clamped to +-Dmax[v]);  pick argmax D - v_load s_j / 100;
                                 after placing on j*: D[k, v, j*] -= size        (deficit tracking; v_load -> inf: JSQ)
    without shares:              pick argmin s_j                                  (least-loaded, JSQ)
SMF configuration variants (network behaviour, not controllers): `selection` = p2c (two capacity-weighted random
candidates, then by s), sessions (least sessions per capacity), static (capacity-weighted random, no load),
weighted_random (random by the shares; v4's JWQ execution, kept for reproduction); `view` = raw | ewma | rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Advisory:
    """What an advisory controller hands to the network. Every field is optional (None = no advice / keep)."""
    shares: np.ndarray = None        # (V, M) target split of each visible class's new sessions over UPFs
    site_shares: np.ndarray = None   # (V, S) target split over sites; the SMF tracks it per site, then picks the
                                     # least loaded UPF within the site
    bias: np.ndarray = None          # (M,) additive load-score offset (UpfOI points), e.g. a risk margin
    migrate: np.ndarray = None       # (C, M) relocation request: change of type counts per UPF (planner's belief)


@dataclass
class SMFConfig:
    selection: str = "least_loaded"  # least_loaded | p2c | sessions | static | weighted_random
    view: str = "raw"                # raw | ewma (whole throughput term) | rate (per-session rate x exact count)
    view_tau_s: float = 0.0          # EWMA time constant of the ewma / rate views
    v_load: float = 1.0              # weight of the load score against the deficit (inf: ignore shares)
    score: str = "relative"          # relative (UpfOI) | absolute_headroom (capacity-aware)
    tag: str = ""                    # name suffix

    def with_(self, **kw):
        return replace(self, **kw)


def eligible(w, v, on, vcnt=None):
    first = w.__dict__.get("_vis_first")                  # cached: first hidden class of each visible class
    if first is None:
        first = w._vis_first = np.array([int(np.flatnonzero(w.vis == u)[0]) for u in range(int(w.vis.max()) + 1)])
        w._any_cap = bool(np.isfinite(w.hard_cap).any())
    js = np.flatnonzero(w.elig[first[v]] & on)
    if vcnt is not None and w._any_cap:
        ok = js[vcnt[js] < w.hard_cap[js]]
        js = ok if len(ok) else js
    return js


@dataclass
class SMF:
    """K SMFs sharing one configuration; each keeps its own deficit state (its views are built by the engine)."""
    cfg: SMFConfig = field(default_factory=SMFConfig)

    def reset(self, w, rng, K):
        self.w, self.rng, self.K = w, rng, K
        self.shares = None; self.site_shares = None; self.bias = None
        self.D = np.zeros((K, w.V, w.M)); self.Dmax = np.full(w.V, 5.0)
        self.capw = w.t_cap / w.t_cap.min()
        self.nS = int(w.upf_site.max()) + 1
        self.DS = np.zeros((K, w.V, self.nS))                 # site-level deficits (site_shares advisories)

    def apply(self, adv: Advisory | None, arr_hat=None):   # [IF:S2] weights from an outside planner
        """Take an advisory at an epoch boundary; fields left None keep the previous advice."""
        if adv is None:
            return
        if adv.shares is not None or adv.site_shares is not None:
            self.shares, self.site_shares = adv.shares, adv.site_shares
            if arr_hat is not None:                                   # windowed deficit clamp, from arrivals
                self.Dmax = np.maximum(2.0, 0.5 * np.maximum(arr_hat, 0.0) / max(self.K, 1))
        if adv.bias is not None:
            self.bias = adv.bias

    def _share_row(self, v, on):
        if self.shares is not None:
            return self.shares[v]
        return None

    def _score(self, js, view):
        s = view[js] + (self.bias[js] if self.bias is not None else 0.0)
        if self.cfg.score == "absolute_headroom":
            s = 100.0 - (100.0 - s) * self.capw[js]
        return s

    def _gumbel_order(self, js, p):
        p = np.maximum(p, 1e-12); p = p / p.sum()
        g = np.log(p) - np.log(-np.log(self.rng.random(len(js))))
        return js[np.argsort(-g)]

    def choose(self, k, v, view, vcnt, on, size=1):
        """Candidate UPFs, preferred first (later ones are retries)."""   # [IF:S1] UPF selection
        w, c = self.w, self.cfg
        js = eligible(w, v, on, vcnt)
        if c.selection == "static":
            return self._gumbel_order(js, w.t_cap[js])
        if self.shares is None and self.site_shares is not None and c.selection == "least_loaded":
            # site-level advice (MPC-J): credit each site its share, take the site furthest
            # behind among those with an eligible UPF, and within it the least loaded UPF on the SMF's view; the
            # other sites' UPFs follow as retries, least loaded first.
            DS = self.DS[k, v]
            DS[:] = np.clip(DS + size * self.site_shares[v], -self.Dmax[v], self.Dmax[v])
            sites = np.unique(w.upf_site[js])
            s_star = sites[np.argmax(DS[sites])]
            sc = self._score(js, view)
            inside = w.upf_site[js] == s_star
            return np.concatenate([js[inside][np.argsort(sc[inside], kind="stable")],
                                   js[~inside][np.argsort(sc[~inside], kind="stable")]])
        row = self._share_row(v, on)
        if c.selection == "weighted_random":
            return self._gumbel_order(js, row[js] if row is not None else w.t_cap[js])
        if c.selection == "sessions":
            return js[np.argsort(vcnt[js] / w.s_cap[js], kind="stable")]
        if row is not None:                                           # standard rule: deficit tracking
            D = self.D[k, v]
            D[:] = np.clip(D + size * row, -self.Dmax[v], self.Dmax[v])
            sc = -self._score(js, view) if np.isinf(c.v_load) else D[js] - c.v_load * self._score(js, view) / 100.0
            return js[np.argsort(-sc, kind="stable")]
        s = self._score(js, view)
        if c.selection == "p2c" and len(js) > 2:
            p = w.t_cap[js] / w.t_cap[js].sum()
            g = np.log(p) - np.log(-np.log(self.rng.random(len(js))))
            o = js[np.argsort(-g)]; so = self._score(o, view)
            two = o[:2][np.argsort(so[:2])]; rest = o[2:]
            return np.concatenate([two, rest[np.argsort(so[2:])]])
        if c.selection == "p2c":
            return js[np.argsort(s)]
        return js[np.argsort(s, kind="stable")]

    def placed(self, k, v, j, size):
        if j is None or self.cfg.selection in ("static", "weighted_random", "sessions"):
            return
        if self.shares is not None:
            self.D[k, v, j] -= size
        elif self.site_shares is not None:
            self.DS[k, v, self.w.upf_site[j]] -= size
