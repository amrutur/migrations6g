"""The plant: sessions per hidden class, lifetime branch and UPF, their survival, and the load on each UPF."""
from __future__ import annotations

import numpy as np

from .constants import DRAIN
from .context import Part
from .streams import stream
from .traffic_source import SyntheticSource


class BurstNoise:
    """Standard Gaussian AR(1) innovations of the burst process, per (hidden class, UPF slot). Each slot has its own
    stream traffic.burst[site, slot within the site], so a slot's noise does not depend on how many sites or slots
    the topology has. Draws are made in blocks of `block` steps per slot (the values do not depend on the block)."""

    def __init__(self, seed, upf_site, C, block=360):
        slot = np.zeros(len(upf_site), int)
        for s in np.unique(upf_site):
            idx = np.flatnonzero(upf_site == s); slot[idx] = np.arange(len(idx))
        self.gens = [stream(seed, "traffic.burst", int(s), int(k)) for s, k in zip(upf_site, slot)]
        self.C, self.block, self.i, self.buf = C, block, block, None

    def initial(self):
        """(C, M) the burst state at t = 0 (stationary: standard normal)."""
        return np.stack([g.standard_normal(self.C) for g in self.gens], 1)

    def next(self):
        """(C, M) the innovations of the next step."""
        if self.i >= self.block:
            if self.buf is None:
                self.buf = np.empty((self.block, self.C, len(self.gens)))
            for j, g in enumerate(self.gens):
                self.buf[:, :, j] = g.standard_normal((self.block, self.C))
            self.i = 0
        self.i += 1
        return self.buf[self.i - 1]


class Plant(Part):
    """The state of the user plane: sessions per hidden class, lifetime branch and UPF, their survival, and the load
    they put on each UPF (the session term, the mean throughput and the burst)."""
    uses = ('pool', 'rec')

    def setup(self, seed, source=None):
        """source: a traffic source (upfsim.traffic_source); default: the synthetic source of `seed`."""
        c = self.ctx; w = c.w
        self.source = SyntheticSource(w.traffic, seed) if source is None else source   # the traffic (policy-independent)
        self.step_k = 0                                            # next traffic step to draw
        self.surv = self.source.survive
        self.a_b = np.exp(-w.dt / w.tcorr)
        self.burst = BurstNoise(seed, w.upf_site, c.C)
        self.xi = self.burst.initial()                             # burst state per (hidden class, UPF)
        self.nb = np.zeros((c.C, c.M, c.B), np.int64)              # sessions per (hidden class, UPF, lifetime branch)
        self.u_unit = self.source.activity0()                     # activity per bundle (mean 1)
        T_h = getattr(w, "heaviness_redraw_s", None)               # mean time a session keeps its heaviness type
        self.redraw_p = 0.0 if not T_h else 1.0 - np.exp(-w.dt / T_h)
        self.ur = np.zeros((c.QU, c.C, c.M, c.B), np.int64) if c.rep else None  # unreported sessions per cohort (true type)
        self.ucur = [0]                                            # the cohort receiving this epoch's arrivals
        self.m_eff = w.m0.copy()  # per-class rate estimate until the first step sets it

    def refresh(self):
        """Recompute the counts, the throughput and the load per UPF from the state."""
        cx = self.ctx
        self.n = self.counts(); self.thr, self.m_eff = self.throughput(self.n)
        self.load = 100.0 * (cx.W_S * self.n.sum(0) / cx.w.s_cap + cx.W_T * (cx.cpu[:, None] * self.thr).sum(0) / cx.w.t_cap)

    def unit_of(self, mv):                                           # (C, M) per-session UpfOI at the class mean rate
        cx = self.ctx
        return 100.0 * (cx.W_S / cx.w.s_cap[None, :] + cx.W_T * mv[cx.w.bundle][:, None] / cx.w.t_cap[None, :])

    def counts(self):
        return self.nb.sum(2)

    def throughput(self, n):
        cx = self.ctx
        f = self.u_unit[cx.w.bundle]
        thr = n * (cx.w.m0 * f)[:, None] + np.sqrt(n) * (cx.w.s0 * f)[:, None] * self.xi
        return np.maximum(thr, 0.0), cx.w.m0 * f

    def load_of(self, n):
        cx = self.ctx
        thr, _ = self.throughput(n)
        return 100.0 * (cx.W_S * n.sum(0) / cx.w.s_cap + cx.W_T * (cx.cpu[:, None] * thr).sum(0) / cx.w.t_cap)

    def unreported(self):
        """(C, M) unreported sessions per true type (report mode)."""
        return self.ur.sum(axis=(0, 3))

    def take(self, c, j, q, pool="any"):
        """Remove q sessions of true type c from UPF j and return them as a packet. Oracle mode: the (B,) branch
        counts. Report mode: (QU + 1, B), row 0 reported, rows 1.. the unreported cohorts, so the sessions keep their
        status when put elsewhere. pool: "any" (uniform over all of j's type-c sessions), "rep" (reported only),
        "unrep" (unreported only)."""
        cx = self.ctx
        if not cx.rep:
            br = cx.rm.multivariate_hypergeometric(self.nb[c, j], q); self.nb[c, j] -= br
            return br
        Uc = self.ur[:, c, j, :]
        G = np.vstack([(self.nb[c, j] - Uc.sum(0))[None, :], Uc])
        if pool == "rep":
            G[1:] = 0
        elif pool == "unrep":
            G[0] = 0
        pk = cx.rm.multivariate_hypergeometric(G.ravel(), q).reshape(G.shape)
        self.nb[c, j] -= pk.sum(0); self.ur[:, c, j, :] -= pk[1:]
        return pk

    def put(self, c, k, pk):
        """Add a packet from take() to UPF k."""
        if not self.ctx.rep:
            self.nb[c, k] += pk
            return
        self.nb[c, k] += pk.sum(0); self.ur[:, c, k, :] += pk[1:]

    def split(self, pk, q):
        """Draw q sessions out of packet pk without replacement: returns (part, rest)."""
        part = self.ctx.rm.multivariate_hypergeometric(pk.ravel(), int(q)).reshape(pk.shape)
        return part, pk - part

    def survive(self):
        """Sessions end (binomial thinning per class, branch and UPF); optionally some sessions re-draw their heaviness type."""
        cx = self.ctx
        dr_ = self.pool.st == DRAIN
        before_ = int(self.nb[:, dr_].sum()) if (self.clock.meas_on and dr_.any()) else 0
        if cx.rep:                                                # memoryless: thin each status group alike
            Rg = cx.rs.binomial(self.nb - self.ur.sum(0), self.surv[None, None, :])
            self.ur = cx.rs.binomial(self.ur, self.surv[None, None, None, :])
            self.nb = Rg + self.ur.sum(0)
        else:
            self.nb = cx.rs.binomial(self.nb, self.surv[None, None, :])
        if before_:
            self.rec.ev["drain_departures"] += before_ - int(self.nb[:, dr_].sum())  # sessions that ended while their UPF drained
        if self.redraw_p > 0:  # heaviness persistence: some sessions re-draw their type
            for v in range(cx.V):
                cs = cx.sib[v]
                if cx.rep:                                        # a re-drawn session is unclassified again
                    Rg = self.nb[cs] - self.ur[:, cs].sum(0)
                    oR = cx.rr.binomial(Rg, self.redraw_p); oU = cx.rr.binomial(self.ur[:, cs], self.redraw_p)
                    self.ur[:, cs] -= oU; self.nb[cs] -= oR + oU.sum(0)
                    tot_ = oR.sum(0) + oU.sum(axis=(0, 1))
                else:
                    out_ = cx.rr.binomial(self.nb[cs], self.redraw_p)       # (KH, M, B) leaving their type
                    tot_ = out_.sum(0)                         # (M, B) re-drawn sessions per UPF and branch
                    self.nb[cs] -= out_
                if tot_.sum():
                    new_ = np.moveaxis(cx.rr.multinomial(tot_, cx.prior[cs] / cx.prior[cs].sum()), -1, 0)
                    self.nb[cs] += new_
                    if cx.rep:
                        self.ur[self.ucur[0], cs] += new_

    def advance_traffic(self):
        """Advance the traffic by one step: per-session activity (daily profile and noise) and the burst noise."""
        self.u_unit = self.source.activity(self.step_k)
        self.xi = self.a_b[:, None] * self.xi + np.sqrt(1 - self.a_b[:, None] ** 2) * self.burst.next()

    def arrivals(self):
        """(V, KH, B) the arrivals of the current step (then the step is complete)."""
        a = self.source.arrivals(self.step_k)
        self.step_k += 1
        return a
