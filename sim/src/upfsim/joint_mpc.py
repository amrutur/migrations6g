"""MPC-J: one LP over all sites that sets per-site counts and the cross-site split of new sessions."""
from __future__ import annotations

import numpy as np

from . import solvelog
from .constants import BOOT, SERVE
from .forecast import CalendarModel
from .count import tail_steps
from .placement import Planner
from .decisions import CountDecision, Decision, PlacementAdvice
from .world import _site_max, elig_groups


class JointMPC(Planner):
    """Case 4 of section 11.1: the LP as the COUNT planner. Receding-horizon, sticky-session version of the fluid
    bound (a), on the fitted forecast instead of the realised demand. One object is both the placement policy
    and the count controller (pass it twice to simulate).

    Per epoch, over the move-blocked horizon (tail_steps): continuous serving count m[s, b] per site and block,
    and the split P[g, s, b] of eligibility group g's NEW load over its eligible sites.
      load[s, b] = sum_g E[g, s] * surv(b) * act_g(b)            existing load stays where it is (sticky)
                 + sum_g sum_{b' <= b} inc_g(b') * P[g, s, b']    new load, placed by the planned split
      load[s, b] <= theta * m[s, b] + z[s, b]
      m[s, b] <= available + landing boot (blocks before the spin-up L); 1 <= m <= usable slots
      min  sum dur_b * (lam_inst * m + w_over / m_now * z) + lam_switch * |diff m| + tie * |P - P_ref|
    P_ref splits each group by the eligible sites' current headroom (theta * m_now - load, floored): a
    JSQ-like default that removes the LP's degeneracy (one epoch's new load is ~0.1 % of the stock, so the
    split is otherwise free); the LP departs from it only where the plan gains (a binding site, a forecast).
    The first block's count is rounded up and applied (the shared lifecycle executes it); P[:, :, 0] is advised
    to the SMFs as this epoch's site weights (PlacementAdvice.site_weights), which they execute with the standard rule
    (deficit tracking against the load; upfsim.smf). Within a site the load is assumed balanced (as MPC-even)."""

    def __init__(self, target=48.0, H=8, spinup=120.0, epoch=60.0, w_over=10.0, lam_inst=0.25, lam_switch=1.0,
                 slots=16, start=4, m_min=1, tail_h=6.0, model=None, view_tau=300.0, tie=1e-2, block_min=15.0):
        self.target, self.H, self.epoch = target, H, epoch
        self.L = int(np.ceil(spinup / epoch))
        self.w_over, self.lam_inst, self.lam_switch = w_over, lam_inst, lam_switch
        self.slots, self.start, self.m_min, self.tail_h = slots, start, m_min, tail_h
        self.model, self.view_tau, self.tie, self.block_min = model, view_tau, tie, block_min
        self.name = f"joint-mpc({target:g})"
        self.P = None; self.failures = 0

    # ---- advisory role (placement) ----
    def reset(self, w, rng, K):
        super().reset(w, rng, K)
        self.G = elig_groups(w)
        self.g_of = np.zeros(w.V, int)
        for gi, (_, vs) in enumerate(self.G):
            self.g_of[vs] = gi

    def advice(self):
        """Site weights of this epoch's new sessions, per bundle (None before the first plan)."""
        if self.P is None:
            return None
        return PlacementAdvice(site_weights=np.array([self.P[self.g_of[v]] for v in range(self.w.V)]))

    # ---- count role ----
    def initial(self, w):
        return np.array([i % self.slots < self.start for i in range(w.M)])

    def decide(self, obs, w):
        """Counts and, in the same Decision, site weights (the count role and the placement role at once)."""
        serving = self.serving(obs, w)
        return Decision(counts=CountDecision(serving), placement=self.advice())

    def serving(self, obs, w):
        from scipy.optimize import linprog
        import scipy.sparse as sp
        t, lc = obs.t, obs.usage
        st, t_ready = obs.state, obs.t_ready
        if self.model is None:
            self.model = CalendarModel(w, self.epoch)
        self.model.observe(lc)
        nS = int(w.upf_site.max()) + 1
        m_now = np.array([int(((w.upf_site == s) & (st == SERVE)).sum()) for s in range(nS)])
        if lc.get("vs_ls") is None:
            return {s: max(int(m_now[s]), self.m_min) for s in range(nS)}
        vs_ls, vs_lt = lc["vs_ls"], lc["vs_lt"]                       # (V, nS)
        H = max(self.H, self.L + 2)
        steps = tail_steps(H, self.tail_h, block_min=self.block_min, epoch=self.epoch)
        nb = len(steps)
        offs = np.array([xs[-1] for _, xs in steps]); dur = np.array([d for d, _ in steps])
        # forecast ratios per locality at each block end (count ratio, throughput ratio)
        nL = int(w.locality.max()) + 1
        CR = np.ones((nL, nb)); CAR = np.ones((nL, nb))
        for loc in range(nL):
            cr, car = self.model.ratios(t, loc, list(offs))
            CR[loc], CAR[loc] = cr, car
        dw = w.spec.dwell
        occ = dw.q * dw.H / (dw.q @ dw.H)
        surv = np.array([(occ * np.exp(-o * self.epoch / dw.H)).sum() for o in offs])     # existing sessions
        loc_v = np.array([int(w.locality[np.where(w.bundle == v)[0][0]]) for v in range(w.V)])
        G = self.G; nG = len(G)
        E = np.zeros((nG, nS, nb)); D = np.zeros((nG, nb))
        for gi, (_, vs) in enumerate(G):
            for v in vs:
                lv = loc_v[v]
                act = CAR[lv] / np.maximum(CR[lv], 1e-9)                   # per-session activity ratio
                E[gi] += vs_ls[v][:, None] * surv[None, :] + vs_lt[v][:, None] * (surv * act)[None, :]
                D[gi] += vs_ls[v].sum() * CR[lv] + vs_lt[v].sum() * CAR[lv]
        New = np.maximum(D - E.sum(1), 0.0)                               # new load still present at block b
        inc = np.diff(np.concatenate([np.zeros((nG, 1)), New], 1), axis=1)
        inc = np.maximum(inc, 0.0)
        # variables: P[g, s, b] (only eligible s), m[s, b], z[s, b], u[s, b] = |m_b - m_{b-1}|
        pidx = {}
        for gi, (sites, _) in enumerate(G):
            for s in sites:
                for b in range(nb):
                    pidx[gi, s, b] = len(pidx)
        nP = len(pidx); im = nP; iz = im + nS * nb; iu = iz + nS * nb; iv = iu + nS * nb; nv = iv + nP
        load_now = (vs_ls + vs_lt).sum(0)
        head = np.maximum(self.target * np.maximum(m_now, 1) - load_now, 1e-3 * self.target)
        Pref = {}
        for gi, (sites, _) in enumerate(G):
            hs = head[sites] / head[sites].sum()
            for s, h_ in zip(sites, hs):
                Pref[gi, s] = h_
        mi = lambda s, b: im + s * nb + b
        zi = lambda s, b: iz + s * nb + b
        ui = lambda s, b: iu + s * nb + b
        r, c, val = [], [], []; beq = []; row = 0
        for gi, (sites, _) in enumerate(G):
            for b in range(nb):
                for s in sites:
                    r.append(row); c.append(pidx[gi, s, b]); val.append(1.0)
                beq.append(1.0); row += 1
        Aeq = sp.csr_matrix((val, (r, c)), shape=(row, nv))
        r, c, val = [], [], []; bub = []; row = 0
        for s in range(nS):
            for b in range(nb):
                # sum_g sum_{b'<=b} inc[g,b'] P[g,s,b'] - theta m[s,b] - z[s,b] <= -sum_g E[g,s,b]
                for gi, (sites, _) in enumerate(G):
                    if s not in sites:
                        continue
                    for b2 in range(b + 1):
                        if inc[gi, b2] > 0:
                            r.append(row); c.append(pidx[gi, s, b2]); val.append(inc[gi, b2])
                r += [row, row]; c += [mi(s, b), zi(s, b)]; val += [-self.target, -1.0]
                bub.append(-E[:, s, b].sum()); row += 1
                # |m_b - m_{b-1}| <= u
                prev = None if b == 0 else mi(s, b - 1)
                for sgn in (1.0, -1.0):
                    r += [row, row]; c += [mi(s, b), ui(s, b)]; val += [sgn, -1.0]
                    if prev is not None:
                        r.append(row); c.append(prev); val.append(-sgn); bub.append(0.0)
                    else:
                        bub.append(sgn * m_now[s])
                    row += 1
        for (gi, s, b), q in pidx.items():                                # |P - P_ref| <= v
            for sgn in (1.0, -1.0):
                r += [row, row]; c += [q, iv + q]; val += [sgn, -1.0]; bub.append(sgn * Pref[gi, s]); row += 1
        Aub = sp.csr_matrix((val, (r, c)), shape=(row, nv))
        cost = np.zeros(nv)
        for s in range(nS):
            for b in range(nb):
                cost[mi(s, b)] = self.lam_inst * dur[b]
                cost[zi(s, b)] = self.w_over * dur[b] / max(m_now[s], 1)
                cost[ui(s, b)] = self.lam_switch
        cost[iv:] = self.tie
        bounds = [(0, None)] * nP + [None] * (nS * nb) + [(0, None)] * (2 * nS * nb) + [(0, None)] * nP
        for s in range(nS):
            smax = _site_max(w, s, self.slots)
            boot = np.where((w.upf_site == s) & (st == BOOT))[0]
            land = [(t_ready[j] - t) / self.epoch for j in boot]
            for b in range(nb):
                hi = smax
                if offs[b] < self.L:                                      # nothing new lands before L
                    hi = min(smax, m_now[s] + sum(1 for x in land if x <= offs[b]))
                bounds[mi(s, b)] = (min(self.m_min, hi), max(hi, self.m_min))
        res = linprog(cost, A_ub=Aub, b_ub=np.array(bub), A_eq=Aeq, b_eq=np.array(beq), bounds=bounds,
                      method="highs")
        solvelog.note("mpcj_solves")
        if res.status != 0:
            self.failures += 1; solvelog.note("mpcj_failures")      # counts held this epoch
            return {s: max(int(m_now[s]), self.m_min) for s in range(nS)}
        x = res.x
        self.P = []
        for gi, (sites, _) in enumerate(G):
            pg = np.zeros(nS)
            for s in sites:
                pg[s] = max(x[pidx[gi, s, 0]], 0.0)
            self.P.append(pg / pg.sum() if pg.sum() > 0 else np.isin(np.arange(nS), sites) / len(sites))
        out = {}
        for s in range(nS):
            boot = np.where((w.upf_site == s) & (st == BOOT))[0]
            land = [(t_ready[j] - t) / self.epoch for j in boot]
            # order for the first block at/after spin-up; scale in on the first block
            bL = int(np.searchsorted(offs, self.L - 1e-9))
            aL = int(np.ceil(x[mi(s, min(bL, nb - 1))] - 1e-6))
            a1 = int(np.ceil(x[mi(s, 0)] - 1e-6))
            committed = m_now[s] + len(boot)
            if aL > committed:
                desired = aL
            elif a1 < m_now[s] and not len(boot):
                desired = a1
            else:
                desired = committed
            out[s] = int(np.clip(desired, self.m_min, _site_max(w, s, self.slots)))
        return out
