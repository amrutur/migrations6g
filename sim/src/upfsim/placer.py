"""Arrivals: new sessions, placed on UPFs by the SMF's selection rule."""
from __future__ import annotations

import numpy as np

from .constants import SERVE
from .context import Part
from .obs import Obs
from .placement import _unit


class Placer(Part):
    """Arrivals: each chunk of new sessions is placed on a UPF by the SMF's selection rule."""
    uses = ('plant', 'pool', 'reports', 'rec')

    def setup(self):
        cx = self.ctx
        self.own = [np.zeros((cx.C, cx.M), np.int64) for _ in range(cx.K)]   # each SMF's own placements
        self.requests = 0                                          # since its last load report
        self.carry = None                                          # place_by_class: rounding carried over

    def place_initial(self):
        """The initial stationary population, placed through the policy."""
        c = self.ctx; w = c.w
        n0 = np.zeros((c.C, c.B), np.int64); init = self.plant.source.initial()
        for v in range(c.V):
            n0[c.sib[v]] = init[v]                                 # (V, KH, B); sib[v] are v's hidden classes
        unit0 = self.reports.unit_rep if c.rep else _unit(w, w.m0 * c.kq)
        obs0 = Obs(0.0, self.plant.counts(), w.m0 * c.kq, w.s0 ** 2 * c.kq ** 2, np.array([n0[s].sum() for s in c.sib], float),
                   np.zeros(c.M), np.zeros(c.M), self.pool.accept.copy())
        dec0 = c.planner.plan(obs0, self.plant.counts())
        adv0 = dec0.placement if dec0 is not None else None
        if adv0 is not None:
            adv0.moves = None                                      # nothing placed yet
        c.smf.apply(adv0, obs0.arr_hat)
        if c.start is not None:                                    # the seeded start state, not the policy's choice
            from .start import spread
            from .streams import stream
            add = spread(c.start[0], w, self.pool.st == SERVE, stream(c.seed, "start.place"))
            self.plant.nb += add
            if c.rep:
                self.plant.ur[self.plant.ucur[0]] += add
            return
        self.place(n0, lambda k: ((unit0 * self.plant.counts()).sum(0), self.plant.counts().sum(0).astype(float)),
                   self.pool.accept, uload=unit0, shared=True)
        self.requests = 0; self.rec.blocked = 0
        for o in self.own:
            o[:] = 0

    def place(self, A_cb, view_fn, accept, uload=None, shared=False):
        """Place arrivals A_cb (C, B) through the policy (v3 chunking); branch mix drawn per placement.
        uload (C, M): per-session load; the SMF views are then built once per call and updated incrementally per
        placement (q sessions of c on j add uload[c, j] * q), instead of calling view_fn per chunk (same values up
        to floating-point summation order). shared: every placement updates every SMF's view (one common view)."""
        cx = self.ctx
        A = A_cb.sum(1)
        Av = np.array([A[s].sum() for s in cx.sib])
        tot = int(Av.sum())
        if tot == 0:
            return 0
        self.requests += tot
        if cx.smf.class_shares is not None:
            return self.place_by_class(A_cb, accept)
        unit = max(1, int(np.ceil(tot / cx.max_chunks)))
        # Chunk compositions (hidden type x branch) for all chunks of the step at once: per visible class, shuffle its
        # arrivals and cut them into chunks -- the same law as drawing each chunk without replacement in turn.
        cls, sizes, comps = [], [], []
        for v in np.where(Av > 0)[0]:
            q = int(np.ceil(Av[v] / unit)); sz = np.full(q, unit); sz[-1] = Av[v] - unit * (q - 1)
            cs = cx.sib[v]; ncb = A_cb[cs].size
            lab = cx.rh.permutation(np.repeat(np.arange(ncb), A_cb[cs].ravel()))
            chunk = np.repeat(np.arange(q), sz)
            comp = np.bincount(chunk * ncb + lab, minlength=q * ncb).reshape(q, len(cs), cx.B)
            cls += [v] * q; sizes += list(sz); comps += list(comp)
        order = cx.rh.permutation(len(cls)); smf_of = cx.rh.integers(0, cx.K, len(cls))
        blk = 0
        views = None
        if uload is not None:
            views = [tuple(np.array(x, float) for x in view_fn(kk)) for kk in range(1 if shared else cx.K)]
        for idx in order:
            v, sz, k = int(cls[idx]), int(sizes[idx]), int(smf_of[idx])
            view, vcnt = views[0 if shared else k] if views is not None else view_fn(k)
            cand = cx.smf.choose(k, v, view, vcnt, accept, sz)
            if len(cand) == 0:                                 # no eligible serving UPF: the chunk is blocked
                blk += sz; cx.smf.placed(k, v, None, sz); continue
            j = int(cand[0]); cs = cx.sib[v]; comp = comps[idx]; qc = comp.sum(1)
            self.plant.nb[cs, j] += comp; self.own[k][cs, j] += qc
            if cx.rep:
                self.plant.ur[self.plant.ucur[0], cs, j] += comp                     # a new session is unreported
            if views is not None:
                view[j] += float(uload[cs, j] @ qc); vcnt[j] += sz
            cx.smf.placed(k, v, j, sz)
        return blk

    def place_by_class(self, A_cb, accept):
        """Full-information placement (an oracle's replay): the arrivals of each hidden class and lifetime branch
        are split over the sites by the advised class_site_weights (C, B, S), and inside a site over its accepting
        UPFs so as to level their loads. Not an SMF rule: no SMF sees the hidden class or the branch. Rounding: a remainder is
        carried per (class, branch, site), so the split is exact over time. Sessions advised to a site with no accepting UPF are blocked."""
        cx = self.ctx; S = cx.smf.nS; sh = cx.smf.class_shares
        if self.carry is None:
            self.carry = np.zeros((cx.C, cx.B, S))
        want = self.carry + A_cb[:, :, None] * sh
        give = np.maximum(np.floor(want + 1e-9), 0.0).astype(np.int64)
        short = A_cb - give.sum(2)                                   # sessions still to hand out
        frac = want - give
        rank = np.argsort(np.argsort(-frac, axis=2), axis=2)         # 0 = the site furthest behind
        give += (rank < np.maximum(short, 0)[:, :, None]).astype(np.int64)
        for c, b in zip(*np.nonzero(short < 0)):                     # rare: more floors than arrivals
            for _ in range(int(-short[c, b])):
                give[c, b, int(np.argmax(give[c, b]))] -= 1
        self.carry = want - give
        blk = 0
        self.plant.refresh()                                         # loads with the placements so far
        ul = 100.0 * (cx.W_S / cx.w.s_cap[None, :] + cx.W_T * (cx.cpu * self.plant.m_eff)[:, None] / cx.w.t_cap[None, :])
        for s in range(S):
            js = np.flatnonzero((cx.w.upf_site == s) & accept); g = give[:, :, s]
            if not g.any():
                continue
            if len(js) == 0:
                blk += int(g.sum()); continue
            # inside the site: fill the accepting UPFs up to one common load level (the plan assumes a site's load
            # is balanced; an even split would keep whatever imbalance an evacuation or a fill left behind)
            ld = self.plant.load[js]; tot_l = float((ul[:, js[0]][:, None] * g).sum())
            srt = np.sort(ld); m = len(js); wts = np.full(m, 1.0 / m)
            for q in range(m, 0, -1):                                 # the q least loaded UPFs share the arrivals
                lam = (tot_l + srt[:q].sum()) / q
                if lam >= srt[q - 1]:
                    wts = np.maximum(lam - ld, 0.0); break
            wts = wts / wts.sum() if wts.sum() > 0 else np.full(m, 1.0 / m)
            wantj = g[:, :, None] * wts[None, None, :]
            add = np.floor(wantj + 1e-9).astype(np.int64)
            rk = np.argsort(np.argsort(-(wantj - add), axis=2), axis=2)
            add += (rk < (g - add.sum(2))[:, :, None]).astype(np.int64)   # (C, B, m)
            add = np.moveaxis(add, 2, 1)                              # (C, m, B)
            self.plant.nb[:, js, :] += add
            if cx.rep:
                self.plant.ur[self.plant.ucur[0]][:, js, :] += add
        return blk

    def arrivals(self):
        """Draw the step's arrivals and place them through the SMFs, each on its own view (snapshot + own placements)."""
        cx = self.ctx
        unit_load = self.reports.unit_rep if cx.rep else \
            100.0 * (cx.W_S / cx.w.s_cap[None, :] + cx.W_T * (self.plant.m_eff * cx.kq)[:, None] / cx.w.t_cap[None, :])
        view_fn = lambda k: (self.reports.snap_load + (unit_load * self.own[k]).sum(0), self.reports.snap_cnt + self.own[k].sum(0))
        A_vhb = self.plant.arrivals()                                                   # (V, KH, B)
        A_cb = A_vhb.reshape(cx.V * cx.KH, cx.B)
        self.reports.arr_epoch += A_vhb.sum((1, 2))
        self.rec.blocked += self.place(A_cb, view_fn, self.pool.accept, uload=unit_load)
