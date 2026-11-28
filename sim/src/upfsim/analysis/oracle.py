"""Full-information oracle: a fluid lower bound for one upfsim configuration (docs/design/oracle_formulation.md).

The oracle knows the whole run: every arrival's hidden class (visible class, heaviness type) and lifetime branch,
the realised arrivals and the realised activity of every locality. It chooses, per 60 s epoch, where each class's
sessions are hosted (site level; inside a site the load is balanced, which is optimal for identical UPFs in a
continuous model), which sessions to move between sites, and a continuous serving count per site.

Data. The traffic (initial population, arrivals, activity) comes from the run's traffic source: the synthetic
source of the seed (named streams no policy touches), or the config's trace file. `extract` reads the same
source, so the oracle is solved on the very traffic the other policies saw.

Types. A fluid type = (origin site, eligible sites, mean rate per session, lifetime branch). Hidden classes that
agree on all four are merged (exact: they are interchangeable in every constraint). Types with one eligible site
carry no decision; their load is a constant.

LP for a load level tau (variables per epoch k and (type i, eligible site s)):
    N[k, i, s]   sessions of type i hosted at s at the end of epoch k
    y[k, i, s]   sessions of type i moved out of s at the start of epoch k (cross-site moves)
    m[k, s]      serving UPFs,  1 <= m <= slots;    P[k, s]  powered UPFs
    sum_s N[k, i, s] = Ntot[k, i]                         (data: the type's population, placement-independent)
    N[k, i, s] >= kappa_i (N[k-1, i, s] - y[k, i, s])     (the rest of the change is inflow: arrivals or moved-in
    y[k, i, s] <= N[k-1, i, s]                             sessions, which are interchangeable)
    Q_s(k) = sum_i a[k, i] N[k, i, s] + Qfix[k, s] <= tau m[k, s]   (measured window; 100 m during the warm-up)
    P[k, s] >= m[k + l, s],  l = 0..L                     (a UPF serving at k + l is powered from k: spin-up)
    min  sum_{k measured} P / 60  +  pi sum y  +  eps sum_{s != origin} N          [UPF-hours]
`floor` solves the least peak with every slot on (linear), the level no policy can beat.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

from .. import runner
from ..traffic_source import SyntheticSource

PI_MPCD = 0.2 / 1000.0 / 0.25 / 60.0        # UPF-hours per moved session at MPC-D's rates (lam_mig / lam_inst)
EPS_AWAY = 2e-9                             # UPF-hours per session-epoch hosted away from its origin: a tie-break
#                                             (every session away for the whole run would cost ~0.2 % of H)
UNIT = 1.0e4                                # sessions per LP unit (conditioning)


def extract(config, seed, overrides=None):
    """Replay the demand stream of (config, seed). Returns the fluid data at epoch resolution."""
    cfg, _, _ = runner.prepare(config, dict(overrides or {}), seeds=[seed])
    w = runner.make_world(cfg)
    epoch = float(cfg["time"]["epoch_s"]); spe = int(round(epoch / w.dt))
    steps = int(w.duration / w.dt); K = steps // spe
    src = runner.make_source(cfg, seed) or SyntheticSource(w.traffic, seed)     # the run's own traffic
    V = w.V; KH = len(w.spec.heaviness.p); B = len(w.spec.dwell.q)
    n0 = np.asarray(src.initial()).reshape(V * KH, B).astype(float)  # (C, B) initial population
    surv = src.survive                                                # (B,) per simulator step
    arr = np.zeros((K, V * KH, B)); act = np.zeros((K, V)); act_step = np.zeros((K * spe, V), np.float32)
    for step in range(K * spe):
        k, j = divmod(step, spe)
        a_ = src.activity(step); act_step[step] = a_
        act[k] += a_ / spe
        arr[k] += src.arrivals(step).reshape(V * KH, B) * surv[None, :] ** (spe - 1 - j)
    S = int(w.upf_site.max()) + 1
    slots = np.array([int(min(runner.pool_slots(cfg), w.site_slots[s])) for s in range(S)])
    first = np.array([int(np.flatnonzero(w.upf_site == s)[0]) for s in range(S)])
    s_cap, t_cap = w.s_cap[first], w.t_cap[first]                     # per UPF, by site
    elig_s = np.array([[bool(w.elig[c, w.upf_site == s].any()) for s in range(S)] for c in range(w.C)])
    kap = surv ** spe                                                 # (B,) per epoch
    # merge (hidden class, branch) into fluid types
    keys, tid = {}, np.zeros((w.C, B), int)
    for c in range(w.C):
        for b in range(B):
            key = (int(w.locality[c]), tuple(elig_s[c]), round(float(w.m0[c] * w.cpu_int[c]), 12), b)
            tid[c, b] = keys.setdefault(key, len(keys))
    nT = len(keys)
    loc = np.array([k_[0] for k_ in keys]); elig = np.array([k_[1] for k_ in keys])
    origin = np.asarray(w.topo.home)[loc]                             # the home site of the type's locality
    rate = np.array([k_[2] for k_ in keys]); kappa = kap[[k_[3] for k_ in keys]]
    A = np.zeros((K, nT)); N0 = np.zeros(nT); loc_act = np.zeros((K, w.traffic.n_localities))
    for c in range(w.C):
        for b in range(B):
            A[:, tid[c, b]] += arr[:, c, b]; N0[tid[c, b]] += n0[c, b]
        loc_act[:, w.locality[c]] = act[:, w.bundle[c]]
    Ntot = np.zeros((K, nT)); x = N0.copy()
    Ncb = np.zeros((K, w.C, B)); xcb = n0.copy()                     # population per (hidden class, branch)
    for k in range(K):
        x = kappa * x + A[k]; Ntot[k] = x
        xcb = kap[None, :] * xcb + arr[k]; Ncb[k] = xcb
    # UpfOI points per session of type i hosted at site s in epoch k: a[k, i, s]
    coef = 100.0 * (w.w_s / s_cap[None, None, :]
                    + w.w_t * (rate[None, :] * loc_act[:, loc])[:, :, None] / t_cap[None, None, :])
    acc = np.asarray(w.topo.access, float)                           # (localities, S) data-plane latency, ms
    dms = np.where(np.isfinite(acc[loc]), acc[loc] - acc[loc, origin][:, None], 0.0)   # (types, S) extra latency
    dms_c = np.where(np.isfinite(acc[w.locality]), acc[w.locality] - acc[w.locality, np.asarray(w.topo.home)[w.locality]][:, None], 0.0)
    start = None
    if cfg["lifecycle"].get("start", "policy") == "home":           # the seeded start state (upfsim.start), per type
        from ..start import home_first
        g, _ = home_first(w, n0.astype(np.int64), src.activity0(), float(cfg["lifecycle"].get("start_level", 48.0)))
        start = np.zeros((nT, S))
        for c in range(w.C):
            for b in range(B):
                start[tid[c, b]] += g[c, b]
    return dict(K=K, S=S, epoch=epoch, k_meas=int(round(w.warmup / epoch)), slots=slots, origin=origin, elig=elig,
                dms=dms, dms_c=dms_c, N0=N0, start=start,
                kappa=kappa, Ntot=Ntot, coef=coef, spinup=float(cfg["sweep"]["spinup_s"][0]), seed=seed,
                sessions=float(Ntot[int(round(w.warmup / epoch)):].sum(1).mean()),
                A=A, arr_cb=arr, tid=tid, bundle=np.asarray(w.bundle), M=int(w.M), upf_site=np.asarray(w.upf_site),
                # what the per-UPF load of the plant needs (predict): per step activity, per class rates and bursts
                spe=spe, dt=float(w.dt), act_step=act_step, Ncb=Ncb, m0=np.asarray(w.m0, float),
                s0=np.asarray(w.s0, float), cpu=np.asarray(w.cpu_int, float), tcorr=np.asarray(w.tcorr, float),
                w_s=float(w.w_s), w_t=float(w.w_t), s_cap=np.asarray(s_cap, float), t_cap=np.asarray(t_cap, float))


def _index(d):
    """Movable types, their away pairs (type, site != origin), and the load when every session is at its origin."""
    mov = np.flatnonzero(d["elig"].sum(1) > 1)
    pairs = np.array([(i, s) for i in mov for s in np.flatnonzero(d["elig"][i]) if s != d["origin"][i]])
    Qhome = np.zeros((d["K"], d["S"]))
    for i in range(len(d["origin"])):
        Qhome[:, d["origin"][i]] += d["coef"][:, i, d["origin"][i]] * d["Ntot"][:, i]
    return mov, pairs, Qhome


LAST = {}                                   # the last solve's solver and constraint violation (diagnostics)
MAX_VIOL = 0.05                             # largest accepted constraint violation (LP units: 1e4 sessions, UpfOI x UPF)
MIN_LEVEL = 5.0                             # the least load level a margin may leave (UpfOI points)
MAX_GAP = 1e-3                              # largest accepted relative gap between the primal and dual objectives


def violation(A, x, rlo, rhi, clo, chi):
    """Largest violation of the rows or bounds by x (in the LP's own units)."""
    Ax = A @ x
    return float(max(np.max(rlo - Ax, initial=0.0), np.max(Ax - rhi, initial=0.0), np.max(clo - x, initial=0.0),
                     np.max(x - chi, initial=0.0)))


TIME_LIMIT = 600.0          # seconds per cuOpt setting


def _solve(c, A, rlo, rhi, clo, chi, threads=4, log=False, solver="cuopt"):
    """Solve min c x, rlo <= A x <= rhi, clo <= x <= chi. solver: "cuopt" (GPU barrier; about a minute at 60 s
    steps over 78 h) or a HiGHS solver name ("ipm": CPU interior point, far slower at that size)."""
    if solver == "cuopt":
        from cuopt.linear_programming import DataModel, Solve, SolverSettings
        from cuopt.linear_programming.solver import solver_parameters as SP
        A = A.tocsr(); dm = DataModel()
        dm.set_csr_constraint_matrix(A.data.astype(np.float64), A.indices.astype(np.int32), A.indptr.astype(np.int32))
        dm.set_constraint_lower_bounds(rlo); dm.set_constraint_upper_bounds(rhi)
        # The objective is scaled to a largest coefficient of 1: with costs of 1e-2 and less the barrier stops with
        # a numerical error at tight tolerances, or returns a loose point.
        cs = 1.0 / max(float(np.abs(c).max()), 1e-300)
        dm.set_objective_coefficients(c * cs); dm.set_variable_lower_bounds(clo); dm.set_variable_upper_bounds(chi)
        # cuOpt's barrier sometimes reports "Optimal" for a point that violates the constraints (and is not
        # deterministic), and with its default presolve it can lose dual feasibility close to the optimum and stop
        # with a numerical error. Every answer is checked, and the next setting is tried if it fails: the default,
        # then no presolve (about three times the iterations), then the Papilo presolve. There is no fallback to
        # another solver: if every setting fails, the status says so.
        ladder = [(3, 1e-6, None), (3, 1e-6, 0), (3, 1e-6, 1), (3, 1e-5, 0)]     # method, tolerance, presolve
        tried = []
        for method, tol, pre in ladder:
            st = SolverSettings()
            st.set_parameter(SP.CUOPT_METHOD, method); st.set_parameter(SP.CUOPT_LOG_TO_CONSOLE, bool(log))
            if pre is not None:
                st.set_parameter(SP.CUOPT_PRESOLVE, pre)
            st.set_optimality_tolerance(tol); st.set_parameter(SP.CUOPT_TIME_LIMIT, TIME_LIMIT)   # a setting that stalls is a failed setting
            sol = Solve(dm, st)
            reason = str(sol.get_termination_reason())
            if "Optimal" not in reason:
                tried.append(reason); continue
            x = np.asarray(sol.get_primal_solution())
            v = violation(A, x, rlo, rhi, clo, chi)
            po, do = float(c @ x), float(sol.get_dual_objective()) / cs
            gap = abs(po - do) / max(1.0, abs(po))
            if v <= MAX_VIOL and gap <= MAX_GAP:
                LAST.clear(); LAST.update(solver=f"cuopt(method {method}, tol {tol:g}" + ("" if pre is None else f", presolve {pre}") + ")", viol=v, gap=gap)
                return "Optimal", x, po
            tried.append(f"violation {v:.3g}, gap {gap:.2g}")
        LAST.clear(); LAST.update(solver="cuopt", viol=None, gap=None, tried=tried)
        return "Failed (cuopt: " + "; ".join(tried) + ")", np.zeros(0), float("nan")
    import highspy
    if hasattr(highspy.Highs, "resetGlobalScheduler"):        # HiGHS refuses a new thread count once its scheduler
        highspy.Highs.resetGlobalScheduler(True)               # has started (e.g. by an earlier cvxpy solve)
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(log)); h.setOptionValue("solver", solver)
    h.setOptionValue("run_crossover", "off"); h.setOptionValue("threads", int(threads))
    A = A.tocsc(); lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], A.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, clo, chi
    lp.row_lower_, lp.row_upper_ = rlo, rhi
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    h.passModel(lp); h.run()
    st = h.modelStatusToString(h.getModelStatus())
    x = np.array(h.getSolution().col_value)
    LAST.clear(); LAST.update(solver=f"highs({solver})", viol=violation(A.tocsr(), x, rlo, rhi, clo, chi) if len(x) else None)
    return st, x, h.getInfo().objective_function_value


def build(d, tau, pi=PI_MPCD, moves=True, eps=EPS_AWAY, floor=False, counts=None, margin=None, away=0.0):
    """The LP of the module docstring, with the origin site's stock substituted out:
    N_home[k, i] = Ntot[k, i] - sum of N[k, i, s] over the away sites s. Variables: N and y on the away pairs, yh
    (moves out of the origin) per movable type. floor=True: minimise the peak t with every slot on, or with the
    serving counts `counts` (K, S) fixed (the integer plan's peak). margin (K, S): UpfOI points taken off tau at
    each site and epoch of the measured window (the burst allowance of `predict`). away: UPF-hours per
    session-hour and ms of extra data-plane latency, charged in the measured window for every session hosted at a
    site further from its locality than its home site (the price of hosting away from the far edge)."""
    K, S, km = d["K"], d["S"], d["k_meas"]
    mov, pairs, Qhome = _index(d)
    P = len(pairs); pi_, ps_ = pairs[:, 0], pairs[:, 1]; nM = len(mov)
    tpos = {i: n for n, i in enumerate(mov)}; tq = np.array([tpos[i] for i in pi_])     # pair -> movable index
    L = int(np.ceil(d["spinup"] / d["epoch"]))
    nN = K * P; nY = K * P if moves else 0; nH = K * nM if moves else 0
    iY = nN; iH = iY + nY; iM = iH + nH; iP = iM + K * S; iT = iP + K * S; nv = iT + (K if floor else 0)      # floor: one peak variable per epoch
    kk, qq = np.meshgrid(np.arange(K), np.arange(P), indexing="ij"); Nix = kk * P + qq
    km_, mm_ = np.meshgrid(np.arange(K), np.arange(nM), indexing="ij"); Hix = iH + km_ * nM + mm_
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    nr = 0

    def add(parts, lo, hi):
        nonlocal nr
        for r, c, v in parts:
            rows.append(np.asarray(r).ravel() + nr); cols.append(np.asarray(c).ravel())
            vals.append(np.broadcast_to(np.asarray(v, float), np.shape(r)).ravel())
        rlo.append(np.asarray(lo, float).ravel()); rhi.append(np.asarray(hi, float).ravel()); nr += len(rlo[-1])

    kq = d["kappa"][pi_]; km1 = d["kappa"][mov]
    Ntm = d["Ntot"][:, mov] / UNIT                                     # (K, nM)
    arr = np.maximum(Ntm[1:] - km1[None, :] * Ntm[:-1], 0.0)            # arrivals of epoch k >= 1
    r1 = (kk[1:] - 1) * nM + tq[None, :]                                # row of (k, type) for k >= 1
    # (h) the origin's inflow is >= 0:  sum_q N[k] - kappa sum_q N[k-1] - kappa yh[k] <= arrivals[k]
    parts = [(r1, Nix[1:], 1.0), (r1, Nix[:-1], -np.tile(kq, (K - 1, 1)))]
    if moves:
        parts.append(((km_[1:] - 1) * nM + mm_[1:], Hix[1:], -np.tile(km1, (K - 1, 1))))
    add(parts, np.full((K - 1) * nM, -np.inf), arr)
    # (h0) the origin's stock at k = 0 is >= 0; with a start state, its inflow in epoch 0 is >= 0 instead:
    # sum_q N[0] <= arrivals[0] + kappa * (start stock away), and (below) N[0] >= kappa * start at each away site
    st0 = d.get("start"); h0 = Ntm[0]; lo0 = None
    if st0 is not None:
        lo0 = kq * st0[pi_, ps_] / UNIT
        aw0 = np.bincount(tq, weights=st0[pi_, ps_], minlength=nM) / UNIT
        h0 = np.maximum(Ntm[0] - km1 * d["N0"][mov] / UNIT, 0.0) + km1 * aw0
    add([(tq, Nix[0], 1.0)], np.full(nM, -np.inf), h0)
    # (b) an away site's inflow is >= 0:  N[k] - kappa N[k-1] + kappa y[k] >= 0
    r = np.arange((K - 1) * P).reshape(K - 1, P)
    parts = [(r, Nix[1:], 1.0), (r, Nix[:-1], -np.tile(kq, (K - 1, 1)))]
    if moves:
        parts.append((r, iY + Nix[1:], np.tile(kq, (K - 1, 1))))
    add(parts, np.zeros((K - 1) * P), np.full((K - 1) * P, np.inf))
    if moves:
        # (d) moves out of an away site and out of the origin are bounded by the stock there
        add([(r, iY + Nix[1:], 1.0), (r, Nix[:-1], -1.0)], np.full((K - 1) * P, -np.inf), np.zeros((K - 1) * P))
        add([((km_[1:] - 1) * nM + mm_[1:], Hix[1:], 1.0), (r1, Nix[:-1], 1.0)], np.full((K - 1) * nM, -np.inf), Ntm[:-1])
    # load at site s: away stock hosted at s adds its load there and removes it from its origin
    lim = np.repeat(np.where(np.arange(K) >= km, tau, 100.0)[:, None], S, 1)
    if margin is not None:
        lim[km:] = np.maximum(tau - np.asarray(margin)[km:], MIN_LEVEL)
    a_s = d["coef"][:, pi_, ps_] * UNIT                                 # (K, P) at the hosting site
    org = d["origin"][pi_]; a_o = d["coef"][:, pi_, org] * UNIT         # (K, P) at the origin
    ks, ss = np.meshgrid(np.arange(K), np.arange(S), indexing="ij"); rs = ks * S + ss
    parts = [(kk * S + ps_[None, :], Nix, a_s), (kk * S + org[None, :], Nix, -a_o)]
    if floor:
        meas = ks >= km
        cap = np.broadcast_to(d["slots"][None, :], (K, S)) if counts is None else np.asarray(counts)
        parts.append((rs[meas], iT + ks[meas], -cap[meas].astype(float)))
        add(parts, np.full(K * S, -np.inf), np.where(meas, -Qhome, 100.0 * cap - Qhome))
        # one peak level: t[k] = t[k + 1] (a chain keeps the matrix sparse; a single column would be dense)
        r_ = np.arange(K - 1)
        add([(r_, iT + r_, 1.0), (r_, iT + r_ + 1, -1.0)], np.zeros(K - 1), np.zeros(K - 1))
    else:
        parts.append((rs, iM + rs, -lim))
        add(parts, np.full(K * S, -np.inf), -Qhome)
        for l in range(L + 1):                                          # power: P[k] >= m[k + l]
            n_ = (K - l) * S; r_ = np.arange(n_).reshape(K - l, S)
            add([(r_, iP + rs[:K - l], 1.0), (r_, iM + rs[l:], -1.0)], np.zeros(n_), np.full(n_, np.inf))
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nr, nv))
    c = np.zeros(nv); clo = np.zeros(nv); chi = np.full(nv, np.inf)
    c[:nN] = eps * UNIT                                                 # every N variable is an away stock
    if lo0 is not None:
        clo[:P] = lo0
    if away and not floor:
        ca = np.zeros((K, P)); ca[km:] = away * d["epoch"] / 3600.0 * d["dms"][pi_, ps_][None, :] * UNIT
        c[:nN] += ca.ravel()
    if moves:
        c[iY:iM] = pi * UNIT; chi[iY:iY + P] = 0.0; chi[iH:iH + nM] = 0.0      # no moves at k = 0
    sl = np.tile(d["slots"].astype(float), K)
    clo[iM:iM + K * S] = 1.0; chi[iM:iM + K * S] = sl; chi[iP:iP + K * S] = sl
    if floor:
        clo[iM:iP + K * S] = 0.0; chi[iM:iP + K * S] = 0.0; c[iT + K - 1] = 1.0
    else:
        c[iP + km * S:iP + K * S] = d["epoch"] / 3600.0
    return dict(c=c, A=A.tocsr(), rlo=np.concatenate(rlo), rhi=np.concatenate(rhi), clo=clo, chi=chi,
                P=P, iY=iY, iH=iH, iM=iM, iP=iP, pairs=pairs, moves=moves, Qhome=Qhome)


def solve(d, tau=None, pi=PI_MPCD, moves=True, floor=False, threads=4, log=False, solver="cuopt", keep=False,
          counts=None, margin=None, away=0.0):
    """Solve O(tau, pi) (or the floor). keep=True: the result also carries the solution (`x`) and the model's
    index (`model`), which to_plan needs."""
    t0 = time.time()
    m = build(d, tau if tau is not None else 100.0, pi=pi, moves=moves, floor=floor, counts=counts, margin=margin,
              away=away)
    t1 = time.time()
    st, x, obj = _solve(m["c"], m["A"], m["rlo"], m["rhi"], m["clo"], m["chi"], threads=threads, log=log, solver=solver)
    K, S, km, P = d["K"], d["S"], d["k_meas"], m["P"]
    out = dict(seed=d["seed"], tau=tau, moves=moves, pi=pi if moves else None, status=st, vars=int(m["A"].shape[1]),
               rows=int(m["A"].shape[0]), build_s=t1 - t0, solve_s=time.time() - t1)
    out.update(solver=LAST.get("solver"), violation=LAST.get("viol"), gap=LAST.get("gap"))
    if st != "Optimal":
        return out
    if keep:
        out["x"], out["model"] = x, {k: v for k, v in m.items() if k not in ("A", "c", "rlo", "rhi", "clo", "chi")}
    N = x[:K * P].reshape(K, P) * UNIT; days = (K - km) * d["epoch"] / 86400.0
    pi_, ps_ = m["pairs"][:, 0], m["pairs"][:, 1]; org = d["origin"][pi_]
    out["away"] = float(N[km:].sum() / d["Ntot"][km:].sum())
    # session-hours x ms of extra latency in the measured window (what `away` prices)
    out["away_smh"] = float((N[km:] * d["dms"][pi_, ps_][None, :]).sum() * d["epoch"] / 3600.0)
    if moves:
        y = x[m["iY"]:m["iM"]] * UNIT
        ym = y[:K * P].reshape(K, P)[km:].sum() + y[K * P:].reshape(K, -1)[km:].sum()
        out["moves_per_sess_day"] = float(ym / d["sessions"] / days)
        out["moves_warmup"] = float((y.sum() - ym) / d["sessions"])
    if floor:
        out["floor"] = float(x[-1]); out["status"] = st
        return out
    Pw = x[m["iP"]:m["iP"] + K * S].reshape(K, S); ms = x[m["iM"]:m["iP"]].reshape(K, S)
    Q = m["Qhome"].copy(); kr = np.repeat(np.arange(K), P)
    np.add.at(Q, (kr, np.tile(ps_, K)), (d["coef"][:, pi_, ps_] * N).ravel())
    np.add.at(Q, (kr, np.tile(org, K)), -(d["coef"][:, pi_, org] * N).ravel())
    out.update(inst_h=float(Pw[km:].sum() * d["epoch"] / 3600.0), peak=float((Q[km:] / ms[km:]).max()),
               m_mean=ms[km:].mean(0).tolist(), at_cap=float((ms[km:, 0] > d["slots"][0] - 1e-6).mean()))
    return out


def site_sessions(d, sol):
    """(K, S) sessions hosted at each site in a solution: each type's stock at its origin, minus what is away, plus
    what other types host there."""
    m, x = sol["model"], sol["x"]; K, S, P = d["K"], d["S"], m["P"]
    pi_, ps_ = m["pairs"][:, 0], m["pairs"][:, 1]
    N = x[:K * P].reshape(K, P) * UNIT
    out = np.zeros((K, S))
    np.add.at(out, (slice(None), d["origin"]), d["Ntot"])
    for q in range(P):
        out[:, ps_[q]] += N[:, q]; out[:, d["origin"][pi_[q]]] -= N[:, q]
    return out


def site_load(d, sol):
    """(K, S) planned load at each site in a solution (UpfOI x UPFs): what its counts must carry."""
    m, x = sol["model"], sol["x"]; K, P = d["K"], m["P"]
    pi_, ps_ = m["pairs"][:, 0], m["pairs"][:, 1]; org = d["origin"][pi_]
    N = x[:K * P].reshape(K, P) * UNIT
    Q = m["Qhome"].copy(); kr = np.repeat(np.arange(K), P)
    np.add.at(Q, (kr, np.tile(ps_, K)), (d["coef"][:, pi_, ps_] * N).ravel())
    np.add.at(Q, (kr, np.tile(org, K)), -(d["coef"][:, pi_, org] * N).ravel())
    return Q


def integer_schedule(d, sol, pi=PI_MPCD, level=None, rho=(0.0, 1.0), mu=None):
    """(K, S) integer serving counts for a solution (O-INT): per site, the least-cost integer path with
    n(k) >= ceil(load(k) / level) (the solution's planned load at its level tau, in every epoch, warm-up included:
    the LP leaves warm-up counts free, so its own counts there are arbitrary), at most one scale-in per epoch (as
    the lifecycle allows), and the costs of a count change: one per serving UPF-epoch, the spin-up for each UPF
    booted, and the moves inside the site that level it. A UPF that starts serving is filled to the site's mean
    (sessions / n moves); a UPF that closes is evacuated (its sessions / n moves). rho = (fill, evacuation): the
    price of such a move as a fraction of pi, the price of a move between sites (the default charges the
    evacuation in full and the fill not at all). mu: moves per second into a filling UPF or out of a closing one
    (None: no limit). With a limit the fill takes sessions / (n mu) seconds, so the count leads the load by that
    time, and a closing UPF stays powered that long. Dynamic programming over the counts, per site."""
    level = sol["tau"] if level is None else level                    # a number, or (K, S)
    m = site_load(d, sol) / np.asarray(level, float)
    sess = site_sessions(d, sol)
    L = int(np.ceil(d["spinup"] / d["epoch"])); c_mv = pi * 3600.0 / d["epoch"]     # UPF-epochs per moved session
    c_f, c_e = rho[0] * c_mv, rho[1] * c_mv
    drain = 0.0 if mu is None else 1.0 / (mu * d["epoch"])           # UPF-epochs a closing UPF stays on, per session
    K, S = m.shape; out = np.zeros((K, S), int)
    for s in range(S):
        nmax = int(d["slots"][s]); lv = np.arange(1, nmax + 1)
        lb = np.clip(np.ceil(m[:, s] - 1e-6), 1, nmax).astype(int)
        if mu is not None:                                            # the count leads the load by the fill time
            lead = np.ceil(sess[:, s] / lb / (mu * d["epoch"]) - 1e-9).astype(int)
            lb0 = lb.copy()
            for k in np.flatnonzero(lead > 0):
                lo = max(k - int(lead[k]), 0); lb[lo:k] = np.maximum(lb[lo:k], lb0[k])
        INF = 1e18
        V = np.where(lv >= lb[0], lv.astype(float), INF)
        back = np.zeros((K, nmax), int)
        step = np.maximum(lv[None, :] - lv[:, None], 0).astype(float)          # [from, to]: UPFs booted
        allowed = lv[:, None] <= lv[None, :]
        for k in range(1, K):
            cand = np.where(allowed, V[:, None] + step * (L + c_f * sess[k, s] / lv[None, :]), INF)
            arg_up = cand.argmin(0); up = cand[arg_up, np.arange(nmax)]         # from any lower or equal level
            down = np.full(nmax, INF); down[:-1] = V[1:] + (c_e + drain) * sess[k, s] / lv[1:]   # close one UPF
            best = np.minimum(up, down); src = np.where(down < up, lv + 1, lv[arg_up]) - 1
            V = np.where(lv >= lb[k], best + lv, INF); back[k] = src
        j = int(np.argmin(V))
        for k in range(K - 1, -1, -1):
            out[k, s] = j + 1; j = back[k, j]
    return out


def schedule_cost(d, sol, n, mu=None):
    """What an integer schedule n (K, S) costs in the measured window: instance-hours (serving, spin-up, and the
    time closing UPFs stay on at the move rate mu), and the moves inside the sites that level them (fill of each
    UPF booted, evacuation of each UPF closed), in sessions."""
    km = d["k_meas"]; L = int(np.ceil(d["spinup"] / d["epoch"])); sess = site_sessions(d, sol)
    dn = np.diff(n, axis=0); up = np.maximum(dn, 0)[km - 1:]; down = np.maximum(-dn, 0)[km - 1:]
    fill = float((up * sess[km:] / n[km:]).sum()); evac = float((down * sess[km:] / n[km - 1:-1]).sum())
    h = d["epoch"] / 3600.0
    return dict(inst_h=float((n[km:].sum() + L * up.sum()) * h + (0.0 if mu is None else evac / mu / 3600.0)),
                fill_moves=fill, evac_moves=evac, count_changes=int((dn[km - 1:] != 0).sum()))


_XI = {}                                    # burst noise of a seed, per (step, class, slot): drawn once


def burst_noise(d):
    """(steps, C, M) float32: the burst state of every UPF slot at every step, as the plant draws it (the streams
    traffic.burst[site, slot] of the seed; the state at step t is the one the step's load is measured with)."""
    key = (d["seed"], d["K"], d["M"])
    if key not in _XI:
        from ..plant import BurstNoise
        C = len(d["m0"]); T = d["K"] * d["spe"]
        bn = BurstNoise(d["seed"], d["upf_site"], C)
        a = np.exp(-d["dt"] / d["tcorr"])[:, None]; g = np.sqrt(1 - a ** 2)
        xi = bn.initial(); out = np.empty((T, C, d["M"]), np.float32)
        for t in range(T):
            xi = a * xi + g * bn.next(); out[t] = xi
        _XI.clear(); _XI[key] = out
    return _XI[key]


def class_sessions(d, sol):
    """(K, C, S) sessions of each hidden class hosted at each site in a solution."""
    m, x = sol["model"], sol["x"]; K, S, P = d["K"], d["S"], m["P"]
    pi_, ps_ = m["pairs"][:, 0], m["pairs"][:, 1]
    N = x[:K * P].reshape(K, P) * UNIT
    nT = len(d["origin"]); sh = np.zeros((K, nT, S)); sh[:, np.arange(nT), d["origin"]] = 1.0
    tot = np.maximum(d["Ntot"], 1e-9)
    for q in range(P):
        f = np.clip(N[:, q] / tot[:, pi_[q]], 0.0, 1.0)
        sh[:, pi_[q], ps_[q]] += f; sh[:, pi_[q], d["origin"][pi_[q]]] -= f
    sh = np.clip(sh, 0.0, 1.0)
    C, B = d["Ncb"].shape[1:]; out = np.zeros((K, C, S))
    for c in range(C):
        for b in range(B):
            out[:, c, :] += d["Ncb"][:, c, b][:, None] * sh[:, d["tid"][c, b], :]
    return out


def predict(d, sol, counts, slots="first"):
    """The load the plant would measure for a plan, with the seed's own burst noise: (steps, S) the worst UPF's
    UpfOI at each site and step, when the site's sessions are split evenly over its counts[k, s] serving UPFs.
    slots: "first": the serving UPFs are the site's first counts[k, s] slots; "all": the worst over every slot of
    the site (covers any choice of slots). The formula is the plant's (Plant.refresh): session term, mean
    throughput and burst, each class's throughput clipped at zero."""
    K, S, spe = d["K"], d["S"], d["spe"]; xi = burst_noise(d)
    ncs = class_sessions(d, sol)                                       # (K, C, S)
    out = np.zeros((K * spe, S)); bun = d["bundle"]
    for s in range(S):
        js = np.flatnonzero(d["upf_site"] == s)
        n = ncs[:, :, s] / np.maximum(counts[:, s], 1)[:, None]        # (K, C) per serving UPF
        for k in range(K):
            t = slice(k * spe, (k + 1) * spe)
            f = d["act_step"][t][:, bun].astype(float)                 # (spe, C)
            jj = js if slots == "all" else js[:counts[k, s]]
            thr = n[k][None, :, None] * (d["m0"] * f)[:, :, None] \
                + np.sqrt(n[k])[None, :, None] * (d["s0"] * f)[:, :, None] * xi[t][:, :, jj]
            thr = np.maximum(thr, 0.0)
            load = 100.0 * (d["w_s"] * n[k].sum() / d["s_cap"][s]
                            + d["w_t"] * (d["cpu"][None, :, None] * thr).sum(1) / d["t_cap"][s])
            out[t, s] = load.max(1)
    return out


def burst_margin(d, sol, counts, slots="first"):
    """(K, S) what the plant's worst step and UPF adds, in each epoch, to the plan's mean load per UPF (UpfOI
    points; may be negative), and the predicted (steps, S) loads it is taken from."""
    pred = predict(d, sol, counts, slots)
    worst = pred.reshape(d["K"], d["spe"], d["S"]).max(1)
    return worst - site_load(d, sol) / np.maximum(counts, 1), pred


def to_plan(d, sol, counts=None, target=None, by_class=True):
    """A scripted plan (upfsim.scripted.Plan) from an oracle solution (solve(..., keep=True), not the floor): per
    epoch, the serving UPFs per site (the oracle's continuous counts, rounded up), and each bundle's split of new
    sessions over the sites (the oracle's inflow at each site; a type with no arrivals in an epoch stays at its home
    site). counts (K, S): the serving counts to use (default: the continuous ones rounded up); each is requested a
    spin-up ahead. target: the load level the lifecycle's scale-in check uses (default: the solution's tau). Moves
    are not carried over (a plan has none yet). by_class: the plan also carries each (hidden class, lifetime branch)'s
    own split, which a replay applies in place of the bundle averages (the oracle places by type; a bundle average
    sends the right number of arrivals away but not the long-lived ones). Returns the Plan."""
    from ..scripted import Plan
    m = sol["model"]; x = sol["x"]
    K, S, P = d["K"], d["S"], m["P"]
    pi_, ps_ = m["pairs"][:, 0], m["pairs"][:, 1]
    N = x[:K * P].reshape(K, P) * UNIT                                 # away stocks
    y = x[m["iY"]:m["iY"] + K * P].reshape(K, P) * UNIT if m["moves"] else np.zeros((K, P))
    kq = d["kappa"][pi_]
    st0 = d.get("start")                                               # epoch 0: over the start stock, if given
    inflow = np.empty((K, P)); inflow[0] = N[0] if st0 is None else np.maximum(N[0] - kq * st0[pi_, ps_], 0.0)
    inflow[1:] = np.maximum(N[1:] - kq * (N[:-1] - y[1:]), 0.0)
    nT = len(d["origin"]); A = d["A"]
    f = np.zeros((K, nT, S)); f[:, np.arange(nT), d["origin"]] = 1.0  # default: every arrival at the home site
    for q in range(P):
        f[:, pi_[q], ps_[q]] = inflow[:, q]
    tot = np.where(A > 1e-9, A, 1.0)
    if st0 is None:                                                    # epoch 0 also places the initial population
        tot[0] = np.where(d["Ntot"][0] > 1e-9, d["Ntot"][0], 1.0)
    for i in np.unique(pi_):                                           # home share = the rest
        aw = f[:, i, :].copy(); aw[:, d["origin"][i]] = 0.0
        share = aw / tot[:, i][:, None]
        tot_aw = share.sum(1)
        sc = np.where(tot_aw > 1.0, 1.0 / np.maximum(tot_aw, 1e-12), 1.0)       # rounding: never more than all
        share *= sc[:, None]
        share[:, d["origin"][i]] = 1.0 - share.sum(1)
        f[:, i, :] = share
    # bundles: average their types' splits, weighted by the bundle's own arrivals
    V = int(d["bundle"].max()) + 1; arr = d["arr_cb"]                 # (K, C, B)
    shares = np.zeros((K, V, S)); wsum = np.zeros((K, V))
    C, B = arr.shape[1:]
    for c in range(C):
        v = d["bundle"][c]
        for b in range(B):
            wgt = arr[:, c, b] + 1e-12
            shares[:, v, :] += wgt[:, None] * f[:, d["tid"][c, b], :]; wsum[:, v] += wgt
    shares /= wsum[:, :, None]
    if counts is None:                                                 # the continuous counts, rounded up
        ms = x[m["iM"]:m["iP"]].reshape(K, S)
        counts = np.clip(np.ceil(ms - 1e-6).astype(int), 1, d["slots"][None, :])
    L = int(np.ceil(d["spinup"] / d["epoch"]))                       # ask a spin-up ahead, so UPFs serve in time
    req = np.array([counts[k:k + L + 1].max(0) for k in range(K)])
    initial = np.zeros(d["M"], bool)
    for s in range(S):
        initial[np.flatnonzero(d["upf_site"] == s)[:counts[0, s]]] = True
    tgt = target if target is not None else sol.get("tau")
    cls = np.zeros((K, C, B, S), np.float32)                           # the type's own split, per (class, branch)
    for c in range(C):
        for b in range(B):
            cls[:, c, b, :] = f[:, d["tid"][c, b], :]
    return Plan(d["epoch"], req, initial, shares, cls if by_class else None,
                dict(source="oracle", seed=d["seed"], tau=sol.get("tau"), target=tgt, moves=bool(m["moves"]),
                     inst_h=sol.get("inst_h")))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tau", type=float, nargs="*", default=[])
    p.add_argument("--variant", choices=["0", "pi", "free"], nargs="+", default=["0"])
    p.add_argument("--solver", default="cuopt")
    p.add_argument("--floor", action="store_true"); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--set", action="append", default=[]); p.add_argument("--out")
    p.add_argument("--log", action="store_true")
    a = p.parse_args(argv)
    import yaml
    ov = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    t0 = time.time(); d = extract(a.config, a.seed, ov)
    print(f"extract {time.time() - t0:.0f}s: K {d['K']} sites {d['S']} slots {d['slots'].tolist()} types {len(d['origin'])} "
          f"sessions {d['sessions']:.0f}", flush=True)
    rows = []
    for var in a.variant:
        kw = dict(moves=var != "0", pi=0.0 if var == "free" else PI_MPCD, threads=a.threads, log=a.log, solver=a.solver)
        for tau in ([None] if a.floor else []) + list(a.tau):
            r = solve(d, tau=tau, floor=tau is None, **kw); r["variant"] = var; rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("build_s", "vars", "rows")},
                  flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
