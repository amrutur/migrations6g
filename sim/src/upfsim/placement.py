"""Placement: an SMF configuration plus an optional advisory planner (see upfsim.smf for the standard SMF rule).

A `Placement` bundles what the network does (SMFConfig: view, selection rule) with what a planner advises
(Planner.plan(obs, n) -> Decision with upfsim.decisions.PlacementAdvice: weights, load-score bias, moves). The constructors below keep
the policy names used in paper2 (Table II); each returns a Placement:

  Static        capacity-weighted random (NRF static `capacity` weight; no load information)
  JSQ           least-loaded in this SMF's view (PFCP load metric snapshot + own placements)
  P2C           power of two choices on the same view (Mitzenmacher)
  GreedyMig     JSQ + greedy rebalancing each epoch on tier-1 measurements (non-planning control)
  TwoTier       tier 1: risk-aware lexicographic LP -> target shares w[v, j] (+ optional migration plan);
                tier 2: per-SMF drift-plus-penalty -- deficit D[k, v, j] accrues w[v, j] per arrival and drains
                per placement; pick argmax_j D[k, v, j] - Vpen * view_j / 100. Vpen -> inf is JSQ; Vpen = 0 is pure
                target tracking. Deficits are clamped to a window (cf. windowed virtual-queue ceilings).
"""
from __future__ import annotations

import numpy as np

from dataclasses import dataclass, field

from . import solvelog
from .forecast import FittedModel
from .decisions import Decision, PlacementAdvice, moves_from_delta
from .smf import SMFConfig
from .smf import eligible as _eligible




class Planner:
    """Placement planner. reset(world, rng, K); initial_advice() -> PlacementAdvice before the first plan (or None);
    plan(obs, n) -> Decision (its placement part) or None, at each epoch boundary (n: the planner's belief of the
    hidden-class counts per UPF)."""
    name = "none"

    def reset(self, w, rng, K):
        self.w, self.rng, self.K = w, rng, K

    def initial_advice(self):
        return None

    def plan(self, obs, n):
        return None


class InPlacePlanner(Planner):
    """Planner written as edits to the count matrix: plan_inplace(obs, n) edits n; the edits become the migration
    request, and advise(adv) adds any other advice."""

    def plan(self, obs, n):
        n0 = n.copy()
        self.plan_inplace(obs, n)
        d = n - n0
        return Decision(placement=self.advise(PlacementAdvice(moves=moves_from_delta(d, self.w) if d.any() else None)))

    def advise(self, adv):
        return adv

    def plan_inplace(self, obs, n):
        return 0


@dataclass
class Placement:
    """What a run uses for placement: the SMF configuration and the advisory planner."""
    smf: SMFConfig = field(default_factory=SMFConfig)
    planner: Planner = field(default_factory=Planner)
    name: str = "jsq"

    # v4 attribute names for the SMF view (registry.smoothed and older scripts set these)
    @property
    def view_tau(self):
        return self.smf.view_tau_s

    @view_tau.setter
    def view_tau(self, tau):
        self.smf = self.smf.with_(view_tau_s=tau, view=self.smf.view if self.smf.view != "raw" else "ewma")

    @property
    def view_mode(self):
        return "rate" if self.smf.view == "rate" else "total"

    @view_mode.setter
    def view_mode(self, mode):
        self.smf = self.smf.with_(view="rate" if mode == "rate" else ("ewma" if self.smf.view_tau_s else self.smf.view))


def qos_theta(w, theta_crit=80.0, max_alts=None):
    """Per-UPF load target: `theta_crit` on UPFs that some QoS-critical class depends on -- a critical class with
    few eligible UPFs (<= max_alts; default: one site's worth) -- and 100 elsewhere. Critical classes that can go
    almost anywhere do not need protected UPFs: they can simply avoid hot ones."""
    max_alts = max_alts or max(2, w.M // 4)
    dep = np.zeros(w.M, bool)
    for c in np.where(w.critical)[0]:
        if w.elig[c].sum() <= max_alts:
            dep |= w.elig[c]
    return np.where(dep, theta_crit, 100.0)



def _unit(w, m_hat):
    """Per-session mean UpfOI contribution a[c, j] and variance contribution b[c, j] (from estimates)."""
    a = 100.0 * (w.w_s / w.s_cap[None, :] + w.w_t * m_hat[:, None] / w.t_cap[None, :])
    return a


class GreedyMigPlanner(InPlacePlanner):
    """Greedy migration each epoch on the planner's counts: move sessions from the riskiest UPF (mean + z sd; z = 0:
    mean load) to the least risky eligible receiver, up to `budget` x sessions per epoch, while the gap exceeds tol."""

    def __init__(self, budget=0.002, tol=2.0, z=0.0, scope="any", cross_budget=None):
        """scope: "any" (receivers anywhere eligible, the original) or "site" (receivers at the source's site).
        cross_budget: cap on cross-site moves per epoch as a share of sessions (None: no cap); once spent, only
        receivers at the source's site remain."""
        self.budget, self.tol, self.z, self.scope, self.cross_budget = budget, tol, z, scope, cross_budget
        self.name = f"greedy" + (f"(z={z:g})" if z else "") + ("[site]" if scope == "site" else "")

    def plan_inplace(self, obs, n):
        w = self.w
        a = _unit(w, obs.m_hat)
        bvar = (100.0 * w.w_t / w.t_cap[None, :]) ** 2 * obs.v_hat[:, None]
        on = obs.on
        mean = (a * n).sum(0); var = (bvar * n).sum(0)
        risk = lambda: np.where(on, mean + self.z * np.sqrt(np.maximum(var, 0)), -np.inf)
        cnt = n.sum(0).astype(float)
        budget = int(self.budget * n.sum()); moved = 0
        xleft = np.inf if self.cross_budget is None else int(self.cross_budget * n.sum())
        for _ in range(5000):
            if budget <= 0:
                break
            r = risk(); j = int(np.argmax(r)); best = None
            for c in np.where(n[:, j] > 0)[0]:
                ks = np.where(w.elig[c] & on & (cnt < w.hard_cap))[0]; ks = ks[ks != j]
                if self.scope == "site" or xleft <= 0:
                    ks = ks[w.upf_site[ks] == w.upf_site[j]]
                if len(ks) == 0:
                    continue
                k = int(ks[np.argmin(r[ks])])
                key = (r[j] - r[k], a[c, j])
                if best is None or key > best[0]:
                    best = (key, c, k)
            if best is None or best[0][0] <= self.tol:
                break
            (gap, _), c, k = best
            q = int(min(n[c, j], budget, max(1, (gap / 2) / max(a[c, j], 1e-9))))
            if w.upf_site[k] != w.upf_site[j]:
                q = int(min(q, xleft)); xleft -= q
            n[c, j] -= q; n[c, k] += q
            mean[j] -= q * a[c, j]; mean[k] += q * a[c, k]
            var[j] -= q * bvar[c, j]; var[k] += q * bvar[c, k]
            cnt[j] -= q; cnt[k] += q; budget -= q; moved += q
        return moved



class TwoTierPlanner(InPlacePlanner):
    """Tier 1 (every epoch): risk-aware lexicographic LP on measured state + observed-arrival forecast.
         Stage A: min tau  s.t. risk_j = mean_j + z * sqrt(var_j) <= tau (sqrt linearised at the current variance,
                  an upper bound -> conservative), hard session caps, eligibility, migration budget.
         Stage B: min churn + eps * sum_j mean_j^2   s.t. risk_j <= tau* + delta     (balance / churn tie-break)
       Tier 2 is the standard SMF rule (upfsim.smf): deficit tracking of the target shares against the load."""

    def __init__(self, Vpen=1.0, z=2.33, mig=0.0, lam_churn=0.2, delta=0.5, eps=0.05, theta_crit=None,
                 horizon=(0.0,), name=None, lam_cross=0.0, cross="allow",
                 cross_budget=None, qp_solver="CLARABEL",
                 sparse=False):
        """lam_cross: extra cost per cross-site migration (per class, the per-site net outflow; normalised like
        lam_churn). cross="forbid": per class and site, migration outflow equals inflow (moves stay in a site).
        cross_budget: cap on cross-site moves per epoch as a share of sessions (None: no cap).
        Migrations are capped at the sessions that survive the epoch, so the modelled population kappa N + z - y
        stays >= 0; the burst sd of a nearly empty UPF is linearised at the mean variance of the serving UPFs at
        its site (so a new UPF is not treated as burst-free). sparse: build the same LP/QP with
        variables only where they can be nonzero (arrival shares on eligible on-UPFs, moves out of slots that hold
        sessions, moves into eligible on-UPFs) instead of full class x slot arrays pinned to zero; same optimum,
        a much smaller problem."""
        self.Vpen, self.z, self.mig, self.lam_churn, self.delta, self.eps = Vpen, z, mig, lam_churn, delta, eps
        self.cross_budget = cross_budget
        self.lam_cross, self.cross, self.qp_solver, self.sparse = lam_cross, cross, qp_solver, sparse
        self.theta_crit, self.horizon = theta_crit, tuple(horizon)
        tag = f"V={Vpen:g},z={z:g}" + (",mig" if mig else "") + (f",qos{theta_crit:g}" if theta_crit else "") \
            + (f",H{int(max(horizon) / 3600)}h" if max(horizon) > 0 else "")
        self.name = name or f"2tier({tag})"

    def reset(self, w, rng, K):
        super().reset(w, rng, K)
        V, M = w.V, w.M
        self.tw = np.zeros((V, M))
        for v in range(V):
            js = _eligible(w, v, np.ones(M, bool))
            self.tw[v, js] = w.t_cap[js] / w.t_cap[js].sum()
        self.failures = 0
        self.theta = qos_theta(w, self.theta_crit) if self.theta_crit else np.full(M, 100.0)

    def initial_advice(self):
        return PlacementAdvice(upf_weights=self.tw.copy())   # capacity-proportional until the first plan

    def plan_inplace(self, obs, n):
        import cvxpy as cp
        w = self.w
        C, M, V = w.C, w.M, w.V
        on = obs.on; onj = np.where(on)[0]
        T = 60.0
        a = _unit(w, obs.m_hat)
        b = (100.0 * w.w_t / w.t_cap[None, :]) ** 2 * obs.v_hat[:, None]
        keep = n * np.exp(-T / w.hold)[:, None]
        # per-arrival mean/variance of a visible class: mix of its hidden classes by current population share
        av = np.zeros((V, M)); bv = np.zeros((V, M)); elv = np.zeros((V, M), bool)
        for v in range(V):
            cs = np.where(w.bundle == v)[0]
            sh = n[cs].sum(1).astype(float) + 1e-9; sh = sh / sh.sum()
            av[v] = (sh[:, None] * a[cs]).sum(0); bv[v] = (sh[:, None] * b[cs]).sum(0)
            elv[v] = w.elig[cs[0]] & on
        E = np.maximum(obs.arr_hat, 0.0)
        if self.sparse:
            return self._plan_sparse(obs, n, a, b, keep, av, bv, elv, E, on, onj, T)
        x = cp.Variable((V, M), nonneg=True)
        cons = [cp.sum(x, axis=1) == 1, cp.multiply(x, 1.0 - elv) == 0]
        if self.mig > 0:
            y = cp.Variable((C, M), nonneg=True); zz = cp.Variable((C, M), nonneg=True)
            elc = w.elig & on[None, :]
            cons += [y <= np.floor(keep), cp.multiply(zz, 1.0 - elc) == 0,
                     cp.sum(y, axis=1) == cp.sum(zz, axis=1),
                     cp.sum(y) <= self.mig * max(n.sum(), 1.0)]
            if self.cross == "forbid" or self.lam_cross > 0 or self.cross_budget is not None:
                Sm = np.stack([(w.upf_site == s_).astype(float) for s_ in range(int(w.upf_site.max()) + 1)], 1)
            if self.cross == "forbid":
                cons.append((y - zz) @ Sm == 0)
            elif self.lam_cross > 0 or self.cross_budget is not None:
                ox = cp.Variable((C, Sm.shape[1]), nonneg=True)
                cons.append(ox >= (y - zz) @ Sm)
                if self.cross_budget is not None:
                    cons.append(cp.sum(ox) <= self.cross_budget * max(n.sum(), 1.0))
            pop = keep + zz - y
        else:
            pop = keep
        # Look-ahead: at offset h the population is pop*exp(-h/H) + the arrivals planned over [0, h] (sessions
        # placed now persist), and per-session intensity follows the calendar/event forecast. Arrival LEVEL comes
        # from observations; only the known calendar SHAPE and the scheduled events come from the world model.
        fa0, fi0 = w.modulation(obs.t)
        risks, cnts = [], []
        V0 = np.maximum((b * n).sum(0), 1e-6)
        for s_ in np.unique(w.upf_site[onj]):                            # a nearly empty UPF: linearise at the
            js = onj[w.upf_site[onj] == s_]                               # site's mean variance, not near zero
            mv = V0[js].mean()
            V0[js] = np.where(V0[js] < 0.1 * mv, mv, V0[js])
        for h in self.horizon:
            fah, fih = w.modulation(obs.t + h)
            gi = fih / np.maximum(fi0, 1e-9)                              # intensity growth per class
            sv = np.array([(fah[w.bundle == vv] / np.maximum(fa0[w.bundle == vv], 1e-9)).mean() for vv in range(V)])
            # arrivals over [0, T+h] that are still present at h: per hidden class, rate * H * (1 - exp(-(T+h)/H))
            Eh = np.zeros(V)
            for vv in range(V):
                cs = np.where(w.bundle == vv)[0]
                sh = n[cs].sum(1).astype(float) + 1e-9; sh = sh / sh.sum()
                Hc = w.hold[cs]
                frac = (sh * Hc * (1.0 - np.exp(-(T + h) / Hc))).sum() / T   # surviving arrivals per epoch-rate
                Eh[vv] = E[vv] * frac * sv[vv]
            surv = np.exp(-h / w.hold)[:, None]
            ah, bh = a * gi[:, None], b * gi[:, None] ** 2
            avh = av * np.array([gi[w.bundle == vv].mean() for vv in range(V)])[:, None]
            bvh = bv * np.array([gi[w.bundle == vv].mean() for vv in range(V)])[:, None] ** 2
            mean_h = cp.sum(cp.multiply(ah, cp.multiply(surv, pop)), axis=0) \
                + cp.sum(cp.multiply(avh, cp.multiply(Eh[:, None], x)), axis=0)
            var_h = cp.sum(cp.multiply(bh, cp.multiply(surv, pop)), axis=0) \
                + cp.sum(cp.multiply(bvh, cp.multiply(Eh[:, None], x)), axis=0)
            risks.append(mean_h + self.z * (np.sqrt(V0) + (var_h - V0) / (2.0 * np.sqrt(V0))) - self.theta)
            cnts.append(cp.sum(cp.multiply(surv, pop), axis=0) + cp.sum(cp.multiply(Eh[:, None], x), axis=0))
            if h == self.horizon[0]:
                mean = mean_h
        risk_all = cp.hstack([r[onj] for r in risks])
        fin = np.where(np.isfinite(w.hard_cap) & on)[0]
        capc = [c_[fin] <= w.hard_cap[fin] for c_ in cnts] if len(fin) else []
        tau = cp.Variable()
        solvelog.note("twotier_solves")
        try:
            pa = cp.Problem(cp.Minimize(tau), cons + capc + [risk_all <= tau])
            pa.solve(solver="HIGHS")
            if pa.status not in ("optimal", "optimal_inaccurate"):        # caps infeasible: drop them
                pa = cp.Problem(cp.Minimize(tau), cons + [risk_all <= tau]); pa.solve(solver="HIGHS")
                capc = []; solvelog.note("twotier_caps_dropped")
            tstar = float(tau.value)
            obj = self.eps * cp.sum_squares(mean[onj]) / len(onj) / 100.0
            if self.mig > 0:
                obj = obj + self.lam_churn * 100.0 * cp.sum(y) / max(n.sum(), 1.0)
                if self.cross != "forbid" and self.lam_cross > 0:
                    obj = obj + self.lam_cross * 100.0 * cp.sum(ox) / max(n.sum(), 1.0)
            pb = cp.Problem(cp.Minimize(obj), cons + capc + [risk_all <= tstar + self.delta])
            pb.solve(solver=self.qp_solver)
            if x.value is None:
                raise RuntimeError(pb.status)
        except Exception:
            self.failures += 1; solvelog.note("twotier_failures")      # previous advice is kept
            self.new_shares = False
            return 0
        return self._finish(np.maximum(x.value, 0) * elv, None if (self.mig <= 0 or y.value is None) else
                            (y.value, zz.value), n)

    def _finish(self, X, yz, n):
        """Adopt the planned shares X (V, M) and execute the planned moves yz = (y, z) (C, M) on n in place."""
        w = self.w; M = w.M
        rs = X.sum(1, keepdims=True)
        self.tw = np.where(rs > 1e-9, X / np.maximum(rs, 1e-12), self.tw)
        self.new_shares = True                                             # (deficit clamp: set by the SMF)
        moved = 0
        if yz is not None:
            yv = np.minimum(np.rint(np.maximum(yz[0], 0)).astype(np.int64), n)
            zv = np.maximum(yz[1], 0)
            groups = [np.arange(M)] if self.cross != "forbid" else \
                [np.where(w.upf_site == s_)[0] for s_ in range(int(w.upf_site.max()) + 1)]
            for c in np.where(yv.sum(1) > 0)[0]:
                for g in groups:                       # forbid: integerise inflow within each site
                    q = int(yv[c, g].sum())
                    if q <= 0:
                        continue
                    if zv[c, g].sum() <= 0:            # no planned receiver: keep the sessions
                        continue
                    share = zv[c, g] / zv[c, g].sum(); add = np.floor(share * q).astype(np.int64)
                    r = int(q - add.sum())                 # largest remainder over the receivers
                    if r > 0:
                        add[np.argsort(-(share * q - add), kind="stable")[:r]] += 1
                    n[c, g] += add - yv[c, g]; moved += q
        return moved

    def _plan_sparse(self, obs, n, a, b, keep, av, bv, elv, E, on, onj, T):
        import cvxpy as cp
        import scipy.sparse as sp
        w = self.w; C, M, V = w.C, w.M, w.V
        ix = np.nonzero(elv)                                                 # (v, j) arrival shares
        Kx = len(ix[0])
        mig = self.mig > 0
        if mig:
            bound = np.floor(keep)
            iy = np.nonzero(bound > 0); iz = np.nonzero(w.elig & on[None, :])
            mig = len(iy[0]) > 0 and len(iz[0]) > 0
        x = cp.Variable(Kx, nonneg=True)
        col = lambda idx, coef, rows=M: sp.csr_matrix((coef, (idx[1], np.arange(len(idx[0])))), shape=(rows, len(idx[0])))
        Rx = sp.csr_matrix((np.ones(Kx), (ix[0], np.arange(Kx))), shape=(V, Kx))
        cons = [Rx @ x == 1]
        if mig:
            Ky, Kz = len(iy[0]), len(iz[0])
            y = cp.Variable(Ky, nonneg=True); zz = cp.Variable(Kz, nonneg=True)
            Ry = sp.csr_matrix((np.ones(Ky), (iy[0], np.arange(Ky))), shape=(C, Ky))
            Rz = sp.csr_matrix((np.ones(Kz), (iz[0], np.arange(Kz))), shape=(C, Kz))
            cons += [y <= bound[iy], Ry @ y == Rz @ zz, cp.sum(y) <= self.mig * max(n.sum(), 1.0)]
            if self.cross == "forbid" or self.lam_cross > 0 or self.cross_budget is not None:
                S_ = int(w.upf_site.max()) + 1
                Gy = sp.csr_matrix((np.ones(Ky), (iy[0] * S_ + w.upf_site[iy[1]], np.arange(Ky))), shape=(C * S_, Ky))
                Gz = sp.csr_matrix((np.ones(Kz), (iz[0] * S_ + w.upf_site[iz[1]], np.arange(Kz))), shape=(C * S_, Kz))
                if self.cross == "forbid":
                    cons.append(Gy @ y - Gz @ zz == 0)
                else:
                    ox = cp.Variable(C * S_, nonneg=True)
                    cons.append(ox >= Gy @ y - Gz @ zz)
                    if self.cross_budget is not None:
                        cons.append(cp.sum(ox) <= self.cross_budget * max(n.sum(), 1.0))

        def lin(cA, cV):
            """Per-UPF sum over classes of cA * pop + over visible classes of cV * x, as (constant, expression)."""
            c0 = (cA * keep).sum(0)
            e = col(ix, cV[ix]) @ x
            if mig:
                e = e + col(iz, cA[iz]) @ zz - col(iy, cA[iy]) @ y
            return c0, e

        fa0, fi0 = w.modulation(obs.t)
        V0 = np.maximum((b * n).sum(0), 1e-6)
        for s_ in np.unique(w.upf_site[onj]):                            # site mean variance (as the dense form)
            js = onj[w.upf_site[onj] == s_]
            mv = V0[js].mean()
            V0[js] = np.where(V0[js] < 0.1 * mv, mv, V0[js])
        risks, cnts = [], []
        for h in self.horizon:                                            # as the dense form (plan_inplace)
            fah, fih = w.modulation(obs.t + h)
            gi = fih / np.maximum(fi0, 1e-9)
            sv = np.array([(fah[w.bundle == vv] / np.maximum(fa0[w.bundle == vv], 1e-9)).mean() for vv in range(V)])
            Eh = np.zeros(V)
            for vv in range(V):
                cs = np.where(w.bundle == vv)[0]
                sh = n[cs].sum(1).astype(float) + 1e-9; sh = sh / sh.sum()
                Hc = w.hold[cs]
                Eh[vv] = E[vv] * (sh * Hc * (1.0 - np.exp(-(T + h) / Hc))).sum() / T * sv[vv]
            surv = np.exp(-h / w.hold)[:, None]
            gv = np.array([gi[w.bundle == vv].mean() for vv in range(V)])[:, None]
            m0, me = lin(a * gi[:, None] * surv, av * gv * Eh[:, None])
            v0, ve = lin(b * gi[:, None] ** 2 * surv, bv * gv ** 2 * Eh[:, None])
            c0, ce = lin(np.broadcast_to(surv, (C, M)), np.broadcast_to(Eh[:, None], (V, M)))
            sq = np.sqrt(V0)
            r0 = m0 + self.z * (sq + (v0 - V0) / (2.0 * sq)) - self.theta
            risks.append(r0[onj] + (me + self.z * ve / (2.0 * sq))[onj])
            cnts.append((c0, ce))
            if h == self.horizon[0]:
                mean0 = (m0[onj], me[onj])
        risk_all = cp.hstack(risks)
        fin = np.where(np.isfinite(w.hard_cap) & on)[0]
        capc = [c0[fin] + ce[fin] <= w.hard_cap[fin] for c0, ce in cnts] if len(fin) else []
        tau = cp.Variable()
        solvelog.note("twotier_solves")
        try:
            pa = cp.Problem(cp.Minimize(tau), cons + capc + [risk_all <= tau])
            pa.solve(solver="HIGHS")
            if pa.status not in ("optimal", "optimal_inaccurate"):
                pa = cp.Problem(cp.Minimize(tau), cons + [risk_all <= tau]); pa.solve(solver="HIGHS")
                capc = []; solvelog.note("twotier_caps_dropped")
            tstar = float(tau.value)
            obj = self.eps * cp.sum_squares(mean0[0] + mean0[1]) / len(onj) / 100.0
            if mig:
                obj = obj + self.lam_churn * 100.0 * cp.sum(y) / max(n.sum(), 1.0)
                if self.cross != "forbid" and self.lam_cross > 0:
                    obj = obj + self.lam_cross * 100.0 * cp.sum(ox) / max(n.sum(), 1.0)
            pb = cp.Problem(cp.Minimize(obj), cons + capc + [risk_all <= tstar + self.delta])
            pb.solve(solver=self.qp_solver)
            if x.value is None:
                raise RuntimeError(pb.status)
        except Exception:
            self.failures += 1; solvelog.note("twotier_failures")
            self.new_shares = False
            return 0
        X = np.zeros((V, M)); X[ix] = np.maximum(x.value, 0)
        yz = None
        if mig and y.value is not None:
            yd = np.zeros((C, M)); yd[iy] = y.value
            zd = np.zeros((C, M)); zd[iz] = zz.value
            yz = (yd, zd)
        return self._finish(X, yz, n)

    def advise(self, adv):
        if getattr(self, "new_shares", False):
            adv.upf_weights = self.tw.copy()
        return adv


class _ForecastWorld:
    """World proxy for a look-ahead placement policy: modulation(t) returns the FITTED forecaster's
    per-locality ratios relative to now (count factor, per-session intensity factor) instead of the
    calendar; every other attribute is the real world's."""

    def __init__(self, w, model, t0, epoch):
        self._w, self._m, self._t0, self._ep, self._cache = w, model, t0, epoch, {}

    def __getattr__(self, k):
        return getattr(self._w, k)

    def modulation(self, t):
        h = (t - self._t0) / self._ep
        if h <= 1e-9:
            one = np.ones(self._w.C); return one, one
        if h not in self._cache:
            nL = int(self._w.locality.max()) + 1
            cr = np.ones(nL); ir = np.ones(nL)
            for loc in range(nL):
                c, a = self._m.ratios(self._t0, loc, [h])
                cr[loc] = c[0]; ir[loc] = a[0] / max(c[0], 1e-9)
            self._cache[h] = (cr[self._w.locality], ir[self._w.locality])
        return self._cache[h]


def two_tier_fit(horizon_h=(0.0, 1.0, 2.0), **kw):
    """Two-tier with a look-ahead over `horizon_h` hours read from its own fitted forecaster (never the
    calendar): tier 1 plans the arrival split against the projected risk at each look-ahead offset."""

    class TwoTierFit(TwoTierPlanner):
        def reset(self, w, rng, K):
            super().reset(w, rng, K)
            self._real, self.model = w, FittedModel()

        def plan_inplace(self, obs, n):
            if obs.usage is not None:
                self.model.observe(obs.usage)
            self.w = _ForecastWorld(self._real, self.model, obs.t, 60.0)
            try:
                return super().plan_inplace(obs, n)
            finally:
                self.w = self._real

    p = TwoTierFit(horizon=tuple(h * 3600.0 for h in horizon_h), **kw)
    p.name = p.name + "+fit"
    return Placement(SMFConfig(v_load=p.Vpen), p, p.name)


class RiskBiasPlanner(Planner):
    """Risk-aware greedy (fairness rival to two-tier's risk term): advises a per-UPF bias z * sd_j, where sd_j is the
    UPF's modelled burst standard deviation in UpfOI units, sqrt(sum_c (100 W_T / t_cap_j)^2 v_hat_c n_cj), from the
    planner observations. The SMF then picks the least view_j + z sd_j. A large UPF at the same relative load has a
    lower relative burst sd, so it is preferred."""

    def __init__(self, z=2.33):
        self.z = z
        self.name = f"risk(z={z:g})"

    def plan(self, obs, n):
        w = self.w
        bvar = (100.0 * w.w_t / w.t_cap[None, :]) ** 2 * obs.v_hat[:, None]
        sd = np.sqrt(np.maximum((bvar * n).sum(0), 0.0))
        return Decision(placement=PlacementAdvice(load_bias=self.z * sd))


class HeadroomBiasPlanner(Planner):
    """QoS-aware greedy: advises bias -theta_j (theta_crit on UPFs a critical class depends on, 100 elsewhere)."""

    def __init__(self, theta_crit=80.0):
        self.theta_crit = theta_crit
        self.name = f"headroom({theta_crit:g})"

    def initial_advice(self):
        return PlacementAdvice(load_bias=-qos_theta(self.w, self.theta_crit))

    def plan(self, obs, n):
        return None


class JWQPlanner(Planner):
    """Join-weighted-queue planner: per-class arrival shares from an epigraph LP each epoch, executed by the standard
    SMF rule (v4 executed them by weighted random selection; SMFConfig(selection='weighted_random') reproduces that).

    LP (per epoch): choose per-visible-class arrival weights P[v, j] (eligible, accepting UPFs) minimising the
    worst projected mean UpfOI at the end of the next `horizon` epochs, given current measured counts, the
    observed-arrival forecast, and per-class mean rates estimated from measurements. A small L1 pull toward
    capacity-proportional weights breaks ties. No per-session load awareness within the epoch."""

    def __init__(self, horizon_epochs=1, epoch=60.0, tie=1e-3):
        self.H, self.epoch, self.tie = horizon_epochs, epoch, tie
        self.name = f"jwq(H={horizon_epochs})"

    def plan(self, obs, n):
        import cvxpy as cp
        w = self.w; V, M = w.V, w.M
        a = _unit(w, obs.m_hat)                                 # (C, M) per-session UpfOI
        base = (a * n).sum(0)
        elig_v = np.array([w.elig[np.where(w.bundle == v)[0][0]] for v in range(V)]) & obs.on[None, :]
        # per visible class: per-session unit load of a NEW session (heaviness mix unknown -> class mean)
        av = np.zeros((V, M))
        for v in range(V):
            cs = np.where(w.bundle == v)[0]
            mix = w.spec.heaviness.p
            av[v] = (mix[:, None] * a[cs]).sum(0)
        arr = np.maximum(obs.arr_hat, 0.0) * self.H
        P = cp.Variable((V, M), nonneg=True); tau = cp.Variable()
        cap = np.where(elig_v, w.t_cap[None, :], 0.0); cap = cap / np.maximum(cap.sum(1, keepdims=True), 1e-12)
        loadj = base + cp.sum(cp.multiply(P, (arr[:, None] * av)), axis=0)
        cons = [cp.sum(P, axis=1) == 1, P[~elig_v] == 0, loadj[obs.on] <= tau]
        prob = cp.Problem(cp.Minimize(tau + self.tie * cp.sum(cp.abs(P - cap))), cons)
        solvelog.note("jwq_solves")
        try:
            prob.solve(solver="HIGHS")
            Pv = np.clip(P.value, 0.0, None) if P.value is not None else cap
            if P.value is None:
                solvelog.note("jwq_fallbacks")                        # capacity-proportional shares
        except Exception:
            Pv = cap; solvelog.note("jwq_fallbacks")
        return Decision(placement=PlacementAdvice(upf_weights=Pv))


# ---- Table II policies as Placements -------------------------------------------------------------------------
def _view(tau, mode):
    if not tau:
        return dict(view="raw", view_tau_s=0.0)
    return dict(view="rate" if mode == "rate" else "ewma", view_tau_s=float(tau))


def JSQ():
    """Least-loaded on the SMF's view (PFCP load report + own placements)."""
    return Placement(SMFConfig(), Planner(), "jsq")


def Static():
    """Capacity-weighted random (NRF static capacity weight; no load information)."""
    return Placement(SMFConfig(selection="static"), Planner(), "static")


def P2C():
    """Power of two choices on the SMF's view (Mitzenmacher)."""
    return Placement(SMFConfig(selection="p2c"), Planner(), "p2c")


def JSQSess():
    """Least sessions per unit capacity (what an SMF knows without UPF load reports)."""
    return Placement(SMFConfig(selection="sessions"), Planner(), "jsq-sess")


def JSQSmooth(view_tau=60.0, view_mode="total"):
    """JSQ on a smoothed view: 'total' smooths the whole throughput term (JSQ-S); 'rate' smooths the per-session
    rate and multiplies by the exact session count (JSQ-R)."""
    return Placement(SMFConfig(**_view(view_tau, view_mode)), Planner(),
                     f"jsq-{'rate' if view_mode == 'rate' else 'ewma'}{view_tau:g}")


def JSQCap(view_tau=0.0, view_mode="total"):
    """Capacity-aware greedy: the UPF with the largest absolute spare capacity (prefers larger UPFs; = JSQ when all
    UPFs have the same capacity)."""
    return Placement(SMFConfig(score="absolute_headroom", **_view(view_tau, view_mode)), Planner(), "jsq-cap")


def JSQHeadroom(theta_crit=80.0):
    return Placement(SMFConfig(), HeadroomBiasPlanner(theta_crit), f"jsq-headroom({theta_crit:g})")


def JSQRisk(z=2.33, view_tau=0.0, view_mode="total", score="relative"):
    """Least view_j + z sd_j (risk-aware greedy)."""
    nm = f"jsq-risk(z={z:g})" + (f"~{view_mode}{view_tau:g}" if view_tau else "") + ("-cap" if score != "relative" else "")
    return Placement(SMFConfig(score=score, **_view(view_tau, view_mode)), RiskBiasPlanner(z), nm)


def GreedyMig(budget=0.002, tol=2.0, z=0.0, scope="any", cross_budget=None):
    """JSQ arrivals + greedy migration (planner) each epoch."""
    p = GreedyMigPlanner(budget=budget, tol=tol, z=z, scope=scope, cross_budget=cross_budget)
    return Placement(SMFConfig(), p, "jsq+" + p.name)


def TwoTier(Vpen=1.0, **kw):
    """Two-tier: risk-aware LP shares (+ optional LP-planned migration), executed by the standard SMF rule."""
    p = TwoTierPlanner(Vpen=Vpen, **kw)
    return Placement(SMFConfig(v_load=Vpen), p, p.name)


def JWQ(horizon_epochs=1, epoch=60.0, tie=1e-3, weighted_random=False):
    """Epigraph-LP shares, executed by the standard SMF rule, or by weighted random selection (weighted_random)."""
    p = JWQPlanner(horizon_epochs, epoch, tie)
    return Placement(SMFConfig(selection="weighted_random" if weighted_random else "least_loaded"), p,
                     p.name + ("[wr]" if weighted_random else ""))
