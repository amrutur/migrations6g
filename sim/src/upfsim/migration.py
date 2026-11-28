"""The migration executor: every move of a session between UPFs, its rate limits, draws and counts."""
from __future__ import annotations

import numpy as np

from .constants import OFF, SERVE
from .context import Part
from .decisions import MoveReport


def route_receivers(dem, upf_site, j, left):
    """Receiver amounts for `left` sessions leaving UPF j, against the planned inflow dem (M,): UPFs at j's site
    first, then the rest, each group in proportion to demand (largest remainder). Uses only planned demand.
    Returns [(receiver, amount, same_site)]."""
    res = []
    for same in (True, False):
        rcv = np.where((dem > 0) & ((upf_site == upf_site[j]) == same))[0]
        if left <= 0 or len(rcv) == 0:
            continue
        share = dem[rcv] * min(1.0, left / dem[rcv].sum())
        alloc = np.floor(share).astype(np.int64)
        r = min(left, int(dem[rcv].sum())) - int(alloc.sum())
        if r > 0:
            alloc[np.argsort(-(share - alloc), kind="stable")[:r]] += 1
        for k, a in zip(rcv, alloc):
            if a > 0:
                res.append((int(k), int(a), same)); left -= int(a)
    return res


def deal_blind(P, amounts, rng):
    """Split a pooled packet P of unreported sessions (any shape; axis 0 = true type) into consecutive draws of the
    given sizes, each uniform without replacement over the whole pool, so which sessions a receiver gets does not
    depend on their hidden type. Returns (parts, rest)."""
    parts = []
    for a in amounts:
        part = rng.multivariate_hypergeometric(P.ravel(), int(a)).reshape(P.shape)
        parts.append(part); P = P - part
    return parts, P


class MigrationExecutor(Part):
    """Every move of a session between UPFs: the rate limits (per source, per receiver, region-wide), which
    sessions move, and the counts by path (routine, fill, evacuation) and scope (within a site, across sites)."""
    uses = ('plant', 'pool', 'reports')

    def setup(self):
        c = self.ctx; life = c.life
        self.src_left = np.full(c.M, life.mu * c.epoch)            # per-source migration budget, this epoch
        self.recv_cap = np.inf if life.mu_recv is None else life.mu_recv * c.epoch
        self.recv_left = np.full(c.M, self.recv_cap)               # per-receiver migration budget, this epoch
        self.glob_left = [np.inf if life.mu_global is None else life.mu_global * c.epoch]
        self.max_src_out = 0.0
        self.mig = dict(routine=0, fill=0, evac=0, forced=0)       # sessions moved, by path (measured window)
        self.mig_x = dict(routine=0, fill=0, evac=0)               # cross-site subset (counted, never acted on)
        self.mig_req = [0]                                         # routine moves requested (before rate limits)
        self.blind_mv = [0, 0]; self.blind_acc = [0, 0]  # routine moves drawn blind (all, cross-site): epoch, measured
        self.xcount = [0]                                          # cross-site sessions moved by move() since reset
        self.mv_types = np.zeros(c.C, np.int64)                    # routine moves this epoch by true type (debug)
        self.mv_types_x = np.zeros(c.C, np.int64)                  # the cross-site ones (debug)
        self.cost = 0.0                                            # migration cost (topology.migration), measured window
        self.report = MoveReport()                                 # what the last epoch's moves did

    def move(self, c, j, k, q, pool="any"):                          # [IF:I2] intra-site (A2), [IF:S9] cross-site
        """Move up to q sessions of hidden class c from UPF j to k (branch mix drawn without replacement from
        j's content), within j's remaining per-source budget and the global budget."""
        q = int(min(q, self.plant.nb[c, j].sum(), self.src_left[j], self.glob_left[0], self.recv_left[k]))
        if q <= 0:
            return 0
        self.plant.put(c, k, self.plant.take(c, j, q, pool))
        self.src_left[j] -= q; self.glob_left[0] -= q; self.recv_left[k] -= q
        if self.ctx.w.upf_site[j] != self.ctx.w.upf_site[k]:
            self.xcount[0] += q
        self._cost(j, k, q)
        return q

    def _cost(self, j, k, q):
        """Count the cost of q sessions moved from UPF j to UPF k (topology.migration), in the measured window."""
        if self.clock.meas_on and q:
            w = self.ctx.w
            self.cost += q * float(w.topo.mig_cost[w.upf_site[j], w.upf_site[k]])

    def execute_report(self, d):                                     # [IF:I1] routine moves, report mode
        """Execute a budget-clipped routine delta d (C, M), expressed in the planner's belief, on the true state. Per visible class v and source UPF j, the outflow requested of type c is served from
        j's REPORTED type-c sessions first; what the belief attributed to unreported sessions is drawn blind from
        j's unreported class-v sessions (their true types are not inspected). Receivers: reported sessions of type c
        go to the UPFs that asked for type c; blind ones to the UPFs with class-v demand left; within the source's
        site first. A source's blind sessions are pooled across true types and each receiver gets a uniform draw
        from the pool, so where a blind session goes does not depend on its hidden type.
        Each moved session keeps its status. Returns the number moved."""
        cx = self.ctx
        moved = 0
        U = self.plant.unreported()

        for v in range(cx.V):
            cs = cx.sib[v]; dv = d[cs]
            if not (dv < 0).any():
                continue
            need = np.maximum(dv, 0).astype(np.int64)          # (KH, M) inflow requested per planned type
            typed, blind = [], []  # typed: (type index, source, packet); blind: (source, pool)
            for j in np.where((dv < 0).any(0))[0]:
                out = np.maximum(-dv[:, j], 0)
                Rj = self.plant.counts()[cs, j] - U[cs, j]
                rem = 0
                for i, c in enumerate(cs):
                    r = int(min(out[i], Rj[i]))
                    if r > 0:
                        typed.append((i, j, self.plant.take(c, j, r, pool="rep")))
                    rem += int(out[i] - r)
                q = int(min(rem, U[cs, j].sum()))
                if q > 0:
                    P = None                                   # (KH, QU + 1, B) pooled blind packet
                    for i, qi in enumerate(cx.rm.multivariate_hypergeometric(U[cs, j], q)):
                        pk = self.plant.take(cs[i], j, int(qi), pool="unrep") if qi > 0 else None
                        if P is None:
                            P = np.zeros((len(cs),) + (pk.shape if pk is not None else (cx.QU + 1, cx.B)), np.int64)
                        if pk is not None:
                            P[i] = pk
                    blind.append((j, P))
            for i, j, pk in typed:
                left = int(pk.sum())
                for k, a, same in route_receivers(need[i], cx.w.upf_site, j, left):
                    part, pk = self.plant.split(pk, a)
                    self.plant.put(cs[i], k, part); left -= a; moved += a
                    self._cost(j, k, a)
                    self.mv_types[cs[i]] += a; need[i, k] -= a
                    if not same:
                        self.xcount[0] += a; self.mv_types_x[cs[i]] += a
                if left > 0:                                   # no receiver left (rounding): back to the source
                    self.plant.put(cs[i], j, pk)
                    self.src_left[j] += left; self.glob_left[0] += left
            for j, P in blind:
                left = int(P.sum())
                plan = route_receivers(need.sum(0), cx.w.upf_site, j, left)
                parts, P = deal_blind(P, [a for _, a, _ in plan], cx.rm)   # uniform over the pool: blind to type
                for (k, a, same), part in zip(plan, parts):
                    for i in range(len(cs)):
                        if part[i].any():
                            self.plant.put(cs[i], k, part[i]); self.mv_types[cs[i]] += int(part[i].sum())
                    left -= a; moved += a; self._cost(j, k, a)
                    self.blind_mv[0] += a
                    if not same:
                        self.xcount[0] += a; self.blind_mv[1] += a
                        self.mv_types_x[cs] += part.reshape(len(cs), -1).sum(1)
                    for ii in np.argsort(-need[:, k], kind="stable"):   # blind arrivals fill planned types
                        t_ = int(min(a, need[ii, k])); need[ii, k] -= t_; a -= t_
                        if a <= 0:
                            break
                if left > 0:
                    for i in range(len(cs)):
                        if P[i].any():
                            self.plant.put(cs[i], j, P[i])
                    self.src_left[j] += left; self.glob_left[0] += left
        return moved

    def reconcile(self, n_old, n_new):
        """Apply a policy's migrations (edits to the (C, M) count view) to the branch-resolved state, clipped to
        the per-source and global budgets (outflow scaled down per source; inflow scaled per class to match)."""
        cx = self.ctx
        d = (n_new - n_old).astype(np.int64)
        out = np.maximum(-d, 0).sum(0).astype(float)
        f = np.where(out > 0, np.minimum(1.0, self.src_left / np.maximum(out, 1.0)), 1.0)
        if out.sum() > 0:
            f = f * min(1.0, self.glob_left[0] / max((out * f).sum(), 1.0))
        if np.any(f < 1.0):
            neg = -np.floor(np.maximum(-d, 0) * f[None, :]).astype(np.int64)
            pos = np.maximum(d, 0)
            for c in range(d.shape[0]):
                want, have = int(pos[c].sum()), int(-neg[c].sum())
                if want > have:                            # scale receivers to the clipped pool
                    sc = pos[c] * have / want; fl = np.floor(sc).astype(np.int64)
                    r = have - fl.sum()
                    if r > 0:
                        fl[np.argsort(-(sc - fl))[:r]] += 1
                    pos[c] = fl
            d = np.where(d < 0, neg, pos)
        if np.isfinite(self.recv_cap):  # receivers: cap inflow, then match outflow per class
            pos = np.maximum(d, 0); neg = np.maximum(-d, 0)
            for j in np.where(pos.sum(0) > self.recv_left)[0]:
                sc = pos[:, j] * (max(self.recv_left[j], 0) / pos[:, j].sum()); fl = np.floor(sc).astype(np.int64)
                pos[:, j] = fl
            for c in range(d.shape[0]):
                want, have = int(pos[c].sum()), int(neg[c].sum())
                if have > want:
                    sc = neg[c] * want / have; fl = np.floor(sc).astype(np.int64)
                    r = want - fl.sum()
                    if r > 0:
                        fl[np.argsort(-(sc - fl))[:r]] += 1
                    neg[c] = fl
            d = pos - neg
            self.recv_left[:] -= pos.sum(0)
        self.src_left[:] -= np.maximum(-d, 0).sum(0); self.glob_left[0] -= float(np.maximum(-d, 0).sum())
        if cx.rep:
            return self.execute_report(d)
        moved = 0
        nS_ = int(cx.w.upf_site.max()) + 1
        for c in np.where(np.abs(d).sum(1) > 0)[0]:
            # cross-site moves = the minimum the edit implies: per site, net outflow of class c
            net = np.bincount(cx.w.upf_site, weights=-d[c].astype(float), minlength=nS_)
            self.xcount[0] += int(np.maximum(net, 0).sum())
            if self.clock.meas_on:                               # sources and receivers are pooled per class, so
                mc = self.ctx.w.topo.mig_cost                    # the pairs are not known: cross-site moves at the
                off = mc[~np.eye(len(mc), dtype=bool)]           # mean cross-site cost
                self.cost += float(np.maximum(net, 0).sum()) * (float(off.mean()) if off.size else 0.0)
                self.cost += float(np.diag(mc).mean()) * max(float(np.maximum(-d[c], 0).sum()) - float(np.maximum(net, 0).sum()), 0.0)
            if cx.life.site_first_reconcile:
                rest = np.zeros(cx.B, np.int64)               # unmatched outflow, pooled across sites
                need = {}
                for s_ in range(nS_):
                    pool = np.zeros(cx.B, np.int64)
                    for j in np.where((d[c] < 0) & (cx.w.upf_site == s_))[0]:
                        br = cx.rm.multivariate_hypergeometric(self.plant.nb[c, j], int(-d[c, j])); self.plant.nb[c, j] -= br; pool += br
                    for j in np.where((d[c] > 0) & (cx.w.upf_site == s_))[0]:
                        q = int(min(d[c, j], pool.sum()))
                        if q > 0:
                            br = cx.rm.multivariate_hypergeometric(pool, q); self.plant.nb[c, j] += br; pool -= br; moved += q
                        if d[c, j] > q:
                            need[j] = int(d[c, j] - q)
                    rest += pool
                for j, q in need.items():
                    br = cx.rm.multivariate_hypergeometric(rest, q); self.plant.nb[c, j] += br; rest -= br; moved += q
                continue
            pool = np.zeros(cx.B, np.int64)
            for j in np.where(d[c] < 0)[0]:
                br = cx.rm.multivariate_hypergeometric(self.plant.nb[c, j], int(-d[c, j])); self.plant.nb[c, j] -= br; pool += br
            for j in np.where(d[c] > 0)[0]:
                br = cx.rm.multivariate_hypergeometric(pool, int(d[c, j])); self.plant.nb[c, j] += br; pool -= br
                moved += int(d[c, j])
                self.mv_types[c] += int(d[c, j])
        return moved

    def waterfill(self, j, q, load, accept):
        """Evacuate up to q sessions from UPF j: per class proportional to content, receivers by headroom."""
        cx = self.ctx
        n = self.plant.counts()
        cls = np.where(n[:, j] > 0)[0]
        if len(cls) == 0:
            return 0, 0
        tot = n[cls, j].sum(); q = int(min(q, tot))
        share = n[cls, j] * q / tot
        qc = np.floor(share).astype(int); rem = q - qc.sum()
        if rem > 0:
            qc[np.argsort(-(share - qc))[:rem]] += 1
        head = np.maximum(cx.life.target - load, 0.0)
        moved = stuck = 0
        for c, qq in zip(cls, qc):
            if qq <= 0:
                continue
            R = np.where(cx.w.elig[c] & accept)[0]; R = R[R != j]
            if cx.life.evac_scope != "any":
                same = R[cx.w.upf_site[R] == cx.w.upf_site[j]]
                if cx.life.evac_scope == "site_only" or (len(same) and head[same].sum() > 0):
                    R = same
            if len(R) == 0:
                stuck += int(qq); continue
            wts = head[R] if head[R].sum() > 0 else cx.w.t_cap[R]
            alloc = cx.rm.multinomial(qq, wts / wts.sum())
            for k, a in zip(R, alloc):
                moved += self.move(c, j, k, a)
        return moved, stuck

    def new_epoch(self):
        """Refill the epoch's migration budgets (per source, per receiver, region-wide)."""
        cx = self.ctx
        self.max_src_out = max(self.max_src_out, float(cx.life.mu * cx.epoch - self.src_left.min()))
        self.src_left[:] = cx.life.mu * cx.epoch; self.recv_left[:] = self.recv_cap
        self.glob_left[0] = np.inf if cx.life.mu_global is None else cx.life.mu_global * cx.epoch

    def execute_moves(self, moves):
        """Execute bundle-level moves (upfsim.decisions.Move): the executor picks the UPFs a move leaves unpinned
        (sources: the source site's UPFs holding the bundle, by load above the site mean, else by the bundle's
        sessions there; receivers: the destination site's eligible serving UPFs, by headroom below the lifecycle
        target, else by capacity) and the sessions (heaviness None: drawn uniformly from the bundle's sessions on the
        source; a heaviness type: reported sessions of that type). A destination outside the bundle's eligibility is
        rejected. Rate limits as for every move. Returns (sessions moved, of which across sites, requested)."""
        cx = self.ctx; w = cx.w; KH = cx.KH
        n = self.plant.counts()
        load = self.reports.est_load(n) if (cx.rep and self.reports.ps_rep is not None) else self.plant.load
        moved = cross = asked = 0
        for m in moves:
            asked += int(m.count)
            cs = cx.sib[m.bundle]
            at_dst = w.upf_site == m.dst_site
            if not w.elig[cs[0]][at_dst].any():
                continue                                           # outside the bundle's eligibility: rejected
            if m.src_upf is not None:
                srcs = np.array([m.src_upf])
            else:
                srcs = np.flatnonzero((w.upf_site == m.src_site) & (self.pool.st != OFF) & (n[cs].sum(0) > 0))
            if not len(srcs):
                continue
            have = n[cs][:, srcs].sum(0).astype(float)
            site_js = np.flatnonzero((w.upf_site == m.src_site) & (self.pool.st != OFF))
            excess = np.maximum(load[srcs] - load[site_js].mean(), 0.0)
            wts = excess if excess.sum() > 0 else have
            q_src = _split(int(m.count), wts, have)
            for j, qj in zip(srcs, q_src):
                if qj <= 0:
                    continue
                if m.dst_upf is not None:
                    recv, alloc = [m.dst_upf], [qj]
                else:
                    recv = np.flatnonzero(at_dst & (self.pool.st == SERVE) & w.elig[cs[0]]); recv = recv[recv != j]
                    if not len(recv):
                        continue
                    head = np.maximum(cx.life.target - load[recv], 0.0)
                    wr = head if head.sum() > 0 else w.t_cap[recv]
                    alloc = cx.rm.multinomial(qj, wr / wr.sum())
                for k, qk in zip(recv, alloc):
                    if qk <= 0:
                        continue
                    if m.heaviness is None:                        # uniform over the bundle's sessions on j
                        avail = self.plant.counts()[cs, j]
                        parts = cx.rm.multivariate_hypergeometric(avail, int(min(qk, avail.sum())))
                        got = sum(self.move(c, j, k, int(qc)) for c, qc in zip(cs, parts) if qc > 0)
                    else:
                        got = self.move(m.bundle * KH + m.heaviness, j, k, int(qk), pool="rep" if cx.rep else "any")
                    moved += got
                    cross += got if w.upf_site[j] != w.upf_site[k] else 0
        return moved, cross, asked


def _split(q, wts, cap):
    """q over len(wts) parts in proportion to wts (largest remainder), each at most cap."""
    wts = np.asarray(wts, float); cap = np.asarray(cap, float)
    if wts.sum() <= 0:
        return np.zeros(len(wts), int)
    sc = q * wts / wts.sum(); fl = np.floor(sc).astype(int)
    r = q - fl.sum()
    if r > 0:
        fl[np.argsort(-(sc - fl), kind="stable")[:r]] += 1
    return np.minimum(fl, cap.astype(int))
