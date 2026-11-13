"""Offline lower bound on energy (docs/joint_formulation.md section 9.3, decision 4: fluid, continuous m).

A clairvoyant planner that knows the realised demand of every visible class at every simulator step, may split
each class's load over its eligible sites fractionally and re-split it every step for free (instantaneous,
costless migration, perfect balance inside a site), and chooses a continuous serving count m_s(k) per site and
epoch. The only lifecycle constraint kept is spin-up: an instance serving at epoch k + l (l <= L) is powered at
epoch k. Every relaxation enlarges the feasible set, so

    min  sum_k sum_s p_s(k) * epoch / 3600          (powered instance-hours)
    s.t. sum_s x_{g,s}(t) = D_g(t)                  each eligibility group's load, split over its sites
         sum_g x_{g,s}(t) <= theta * m_s(k(t)) + z_s(t)   (z = overload slack, heavily penalised, reported)
         p_s(k) >= m_s(k + l),  l = 0..L;   1 <= m_s(k) <= slots

lower-bounds the powered instance-hours of every online policy whose worst UPF stays <= theta (peak, not p99).
Demand is recorded from a JSQ + reactive run with the same seed: class demand is placement-independent up to
the per-UPF burst draws (whose aggregate has the same law under any split).

    python -m upfsim.analysis.bound --seeds 1 2 3      # -> docs/figures/data/joint_bound.json
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from ..constants import SITES, TYPES
from ..count import Reactive
from ..engine import Life, simulate4
from ..placement import JSQ
from ..world import build4

SLOTS = 16


def groups(w):
    """Eligibility groups: (member visible classes, eligible sites). Visible class v = site * len(TYPES) + type."""
    out = {}
    for v in range(w.V):
        s, ti = divmod(v, len(TYPES))
        kind = TYPES[ti][6]
        if kind == "region":
            key = ("region",); sites = tuple(range(SITES))
        elif kind == "neigh":
            key = ("neigh", s); sites = tuple(x for x in range(SITES) if abs(x - s) <= 1)
        else:
            key = ("local", s); sites = (s,)
        out.setdefault(key, (sites, []))[1].append(v)
    return [(sites, np.array(vs)) for sites, vs in out.values()]


def record_demand(seed, duration_h=78.0, warmup_h=30.0, spinup=120.0, rush_h=(38.0, 40.0)):
    """Same world as studies/joint_frontier.py (30 h warm-up, 48 h measured, rush on day 2)."""
    w = build4(duration_h=duration_h, warmup_h=warmup_h, dt=10.0, upf_per_site=SLOTS, surge_h=tuple(rush_h))
    rec = []
    simulate4(w, JSQ(), Reactive(48.0), life=Life(), seed=seed, spinup=spinup, record=rec)
    return w, np.array(rec)                                   # (steps, V)


def solve_bound(w, D_v, theta, epoch=60.0, spinup=120.0, slots=SLOTS, m_min=1.0, pen=1e4):
    """Oracle (a): the fluid LP (continuous counts)."""
    G = groups(w)
    T = D_v.shape[0]; spe = int(round(epoch / w.dt)); E = int(np.ceil(T / spe)); L = int(np.ceil(spinup / epoch))
    Dg = np.stack([D_v[:, vs].sum(1) for _, vs in G], 1)       # (T, groups)
    pairs = [(g, s) for g, (sites, _) in enumerate(G) for s in sites]
    P = len(pairs)
    nx = T * P; im = nx; ip = im + E * SITES; iz = ip + E * SITES; nv = iz + T * SITES
    xi = lambda t, q: t * P + q
    mi = lambda k, s: im + k * SITES + s
    pi = lambda k, s: ip + k * SITES + s
    zi = lambda t, s: iz + t * SITES + s
    # equality: sum over eligible sites of x = group demand
    r, c, v = [], [], []
    beq = np.zeros(T * len(G))
    for t in range(T):
        for q, (g, s) in enumerate(pairs):
            r.append(t * len(G) + g); c.append(xi(t, q)); v.append(1.0)
        beq[t * len(G): (t + 1) * len(G)] = Dg[t]
    Aeq = sp.csr_matrix((v, (r, c)), shape=(T * len(G), nv))
    # inequalities
    r, c, v = [], [], []; row = 0
    for t in range(T):
        k = t // spe
        for s in range(SITES):
            for q, (g, s2) in enumerate(pairs):
                if s2 == s:
                    r.append(row); c.append(xi(t, q)); v.append(1.0)
            r += [row, row]; c += [mi(k, s), zi(t, s)]; v += [-theta, -1.0]
            row += 1
    for k in range(E):
        for s in range(SITES):
            for l in range(L + 1):
                if k + l < E:
                    r += [row, row]; c += [mi(k + l, s), pi(k, s)]; v += [1.0, -1.0]; row += 1
    Aub = sp.csr_matrix((v, (r, c)), shape=(row, nv))
    cost = np.zeros(nv)
    cost[ip: iz] = epoch / 3600.0
    cost[iz:] = pen * w.dt / 3600.0
    bounds = [(0, None)] * nx + [(m_min, slots)] * (E * SITES) + [(0, slots)] * (E * SITES) + [(0, None)] * (T * SITES)
    res = linprog(cost, A_ub=Aub, b_ub=np.zeros(row), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    xs = res.x
    inst_h = float(xs[ip: iz].sum() * epoch / 3600.0)
    z = xs[iz:].reshape(T, SITES)
    return dict(theta=theta, integer=False, inst_h=inst_h, overload_unit_h=float(z.sum() * w.dt / 3600.0),
                overload_steps=float((z.max(1) > 1e-6).mean()),
                m_serv=xs[im: ip].reshape(E, SITES).sum(1).tolist())


def integer_bound(w, D_v, theta, epoch=60.0, spinup=120.0, **kw):
    """Oracle (b), a valid lower bound for integer counts (a full-horizon MILP does not solve in 10 min).

    Per epoch k, the fluid LP restricted to that epoch's steps gives the least total serving count m*(k); any
    integer solution serves an integer total >= m*(k), hence >= ceil(m*(k)). An instance serving at k + l
    (l <= L) is powered at k, so powered(k) >= max_{l <= L} ceil(m*(k + l)). Summing gives the bound. (Per-site
    integrality is relaxed to an integer total, so this is still a bound, slightly below the per-site MILP.)"""
    spe = int(round(epoch / w.dt)); T = D_v.shape[0]; E = int(np.ceil(T / spe)); L = int(np.ceil(spinup / epoch))
    m_star = np.array([solve_bound(w, D_v[k * spe:(k + 1) * spe], theta, epoch=epoch, spinup=0.0, **kw)["inst_h"]
                       * 3600.0 / epoch for k in range(E)])
    m_int = np.ceil(m_star - 1e-6)
    p = np.array([m_int[k: k + L + 1].max() for k in range(E)])
    return dict(theta=theta, integer=True, inst_h=float(p.sum() * epoch / 3600.0),
                fluid_epochwise_inst_h=float(m_star.sum() * epoch / 3600.0), m_serv=m_int.tolist())


def job(a):
    seed, thetas, integer = a
    w, D = record_demand(seed)
    out = [dict(seed=seed, **solve_bound(w, D, th)) for th in thetas]
    if integer:
        out += [dict(seed=seed, **integer_bound(w, D, th)) for th in thetas]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--theta", type=float, nargs="+", default=[48.0, 52.0, 56.0, 60.0])
    p.add_argument("--integer", action="store_true", help="also solve oracle (b): integer-count lower bound")
    p.add_argument("--out", default="docs/figures/data/joint_bound.json")
    a = p.parse_args(argv)
    with ProcessPoolExecutor(len(a.seeds)) as ex:
        rows = [r for rs in ex.map(job, [(s, a.theta, a.integer) for s in a.seeds]) for r in rs]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    for th, ig in [(th, ig) for ig in sorted({r["integer"] for r in rows}) for th in a.theta]:
        rs = [r for r in rows if r["theta"] == th and r["integer"] == ig]
        print("integer" if ig else "fluid  ", end=" ")
        print(f"theta {th:4.0f}  bound inst-h {np.mean([r['inst_h'] for r in rs]):7.1f} "
              f"(seeds {[round(r['inst_h'], 1) for r in rs]})  unavoidable overload steps "
              f"{100 * np.mean([r.get('overload_steps', 0.0) for r in rs]):.3f}%", flush=True)


if __name__ == "__main__":
    main()
