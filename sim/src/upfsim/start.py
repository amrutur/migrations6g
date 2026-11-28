"""The seeded start state: where the sessions present at t = 0 sit, the same for every policy and for the oracle.

The population at t = 0 is the traffic source's (stream traffic.initial of the run's seed). By default it is
placed through the run's own placement policy, so two policies start from different states and a run needs a
warm-up. With `lifecycle.start: home` it is placed by a fixed rule instead, so a seed gives one start state:

    home first   every session at the home site of its locality;
    overflow     a site whose load at t = 0 is above `level` UpfOI with every usable slot on hands sessions of its
                 movable classes to their nearest eligible site with room below `level`, in class order;
    in the site  an even split over the serving UPFs (the remainder by the stream start.place).

The serving UPFs at t = 0 are the first ceil(site load / target) slots of each site (the run's target), or the
plan's for a scripted controller. The oracle takes the same per-site stocks as its initial condition.
"""
from __future__ import annotations

import numpy as np


def unit_load(w, act0):
    """(C, S) UpfOI points one session of hidden class c puts on a UPF of site s at t = 0."""
    S = int(w.upf_site.max()) + 1
    first = np.array([int(np.flatnonzero(w.upf_site == s)[0]) for s in range(S)])
    cpu = getattr(w, "cpu_int", None); cpu = np.ones(w.C) if cpu is None else np.asarray(cpu, float)
    rate = cpu * w.m0 * np.asarray(act0, float)[w.bundle]
    return 100.0 * (w.w_s / w.s_cap[first][None, :] + w.w_t * rate[:, None] / w.t_cap[first][None, :])


def usable_slots(w):
    per = np.bincount(w.upf_site).astype(float)
    return per if w.site_slots is None else np.minimum(per, np.asarray(w.site_slots, float))


def home_first(w, n0, act0, level):
    """n0 (C, B) sessions at t = 0 -> (g, Q): g (C, B, S) sessions per hidden class, branch and site, and Q (S,)
    the load they put on each site (UpfOI points x UPFs)."""
    n0 = np.asarray(n0, np.int64); C, B = n0.shape; S = int(w.upf_site.max()) + 1
    u = unit_load(w, act0); cap = level * usable_slots(w)
    home = np.asarray(w.topo.home)[w.locality]                       # (C,)
    elig = np.array([[bool(w.elig[c, w.upf_site == s].any()) for s in range(S)] for c in range(C)])
    acc = np.asarray(w.topo.access, float)[w.locality]               # (C, S) ms
    g = np.zeros((C, B, S), np.int64); g[np.arange(C), :, home] = n0
    Q = (u[:, None, :] * g).sum((0, 1))
    for s in np.flatnonzero(Q > cap + 1e-9):
        for c in np.flatnonzero(home == s):
            alts = [t for t in np.argsort(acc[c], kind="stable") if t != s and elig[c, t] and np.isfinite(acc[c, t])]
            for t in alts:
                for b in range(B):
                    q = int(min(g[c, b, s], np.ceil((Q[s] - cap[s]) / u[c, s]), np.floor(max(cap[t] - Q[t], 0.0) / u[c, t])))
                    if q > 0:
                        g[c, b, s] -= q; g[c, b, t] += q; Q[s] -= q * u[c, s]; Q[t] += q * u[c, t]
                if Q[s] <= cap[s] + 1e-9:
                    break
            if Q[s] <= cap[s] + 1e-9:
                break
    return g, Q


def serving_at_start(w, Q, target):
    """(M,) bool: the first ceil(Q_s / target) usable slots of each site serve at t = 0 (at least one)."""
    on = np.zeros(w.M, bool); slots = usable_slots(w)
    for s in range(len(Q)):
        k = int(np.clip(np.ceil(Q[s] / target - 1e-9), 1, slots[s]))
        on[np.flatnonzero(w.upf_site == s)[:k]] = True
    return on


def spread(g, w, serving, rng):
    """g (C, B, S) -> (C, M, B): an even split over each site's serving UPFs, the remainder to UPFs drawn by rng."""
    C, B, S = g.shape; nb = np.zeros((C, w.M, B), np.int64)
    for s in range(S):
        js = np.flatnonzero((w.upf_site == s) & serving)
        if not g[:, :, s].any():
            continue
        if len(js) == 0:
            raise ValueError(f"start state: site {s} holds sessions and has no serving UPF")
        m = len(js); base, rem = np.divmod(g[:, :, s], m)             # (C, B)
        nb[:, js, :] += base[:, None, :]
        for c, b in zip(*np.nonzero(rem)):
            nb[c, rng.choice(js, int(rem[c, b]), replace=False), b] += 1
    return nb
