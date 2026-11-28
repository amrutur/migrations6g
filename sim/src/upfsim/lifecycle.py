"""The lifecycle procedure shared by all policies: its parameters (Life), the UPF pool, and the procedure itself:
boot, fill a new UPF, drain and evacuate a closing one, apply the count controller's decision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import BOOT, DRAIN, EVAC, OFF, SERVE
from .context import Part
from .placement import _unit


@dataclass
class Life:
    """Shared lifecycle procedure parameters (formulation section 6).

    Drain: a closed UPF is evacuated (migration) once it holds <= theta_d sessions OR T_d seconds have passed
    since it was closed; it powers off when empty. Presets:
      immediate consolidation   T_d = 0                     (theta_d irrelevant)
      drain with deadline       theta_d = 0, T_d = deadline (attrition, then evacuate what is left)
      pure attrition            theta_d = 0, T_d = inf      (never migrates; retires when empty)
    Migration budget: one per-source budget of mu * epoch sessions per control epoch, shared by routine
    (placement-policy) migrations, fill-assist and evacuation; evacuation is paced at mu * dt per step within it.
    mu_global (optional) caps all migrations in the region per second (SMF/control-plane signalling)."""
    theta_d: float = 0.0
    T_d: float = 0.0
    mu: float = 1000.0            # migrations per second per source UPF
    fill_assist: bool = True  # migrate into a newly serving UPF up to the site's mean LOAD (from above-mean-load peers)
    target: float = 48.0          # headroom reference for water-filling (UpfOI); paper target
    fill_tol: float = 0.5         # fill-assist stops when the new UPF is within this many UpfOI points of the mean
    fill_rule: str = "load"       # fill to the site's mean "load" (v3+) or mean session "count" (the naive v2 rule)
    fill_pick: str = "random"     # which donor sessions fill a new UPF: "random" (blind) | "heavy" (identifiable
                                  # sessions of the heaviest reported types first) | "light"
                                  # (lightest reported types first; under fill by load, as many as the load needs)
    mu_global: float = None       # region-wide migrations per second (None = no global cap)
    mu_recv: float = None         # migrations per second into one receiving UPF (None = no cap)
    release_s: float = 0.0        # powered time charged after a UPF empties, until its resource is released
    # migration scope (formulation sections 0, 4; item 12).
    evac_scope: str = "site_first"  # evacuation receivers: "site_first" (same-site receivers with headroom if any,
                                  # else any), "any" eligible UPF, "site_only" (never across sites; else release).
                                  # Default "site_first" since v4 (2026-11-10): a cross-site move changes the anchor
                                  # and the UE's IP address, so an operator crosses sites only when the site is full.
                                  # v3 results used "any" (about 60 % of evacuated sessions crossed sites).
    site_first_reconcile: bool = False  # routine edits: pair outflow and inflow within a site before pooling
    evac_release: bool = False    # standards-only: at evacuation, forced re-establishment of the remaining sessions
                                  # through placement, counted as "forced") instead of migrating them
    start: str = "policy"         # the sessions at t = 0: placed through the "policy", or by the fixed rule "home"
                                  # (upfsim.start: one start state per seed, for every policy and the oracle)
    start_level: float = 48.0     # "home": a site above this UpfOI with every slot on hands sessions to the next site
    fill_release: bool = False    # fill by re-establishment: fill-assist force-re-establishes
                                  # the donor sessions it selects (network-triggered release with reactivation, TS 23.501
                                  # 5.6.9.3 NOTE 2) and they re-establish through placement, instead of migrating;
                                  # same targets and rate limit; counted as "fill_rel" (one session break each)

    @staticmethod
    def immediate(**kw):
        return Life(theta_d=0.0, T_d=0.0, **kw)

    @staticmethod
    def deadline(T_d, **kw):
        return Life(theta_d=0.0, T_d=T_d, **kw)

    @staticmethod
    def attrition(**kw):
        return Life(theta_d=0.0, T_d=np.inf, **kw)

    @staticmethod
    def standards(T_d=3600.0, **kw):
        """Standards-only deployment (section 0): no transparent load-driven moves. No fill-assist; a scale-in
        drains by attrition until the deadline T_d, then the remaining sessions undergo forced re-establishment
        through placement (PSA change, counted as "forced"). Placement policies should not migrate."""
        return Life(theta_d=0.0, T_d=T_d, fill_assist=False, evac_release=True, **kw)


class UPFPool(Part):
    """Each UPF slot's lifecycle state (OFF, BOOT, SERVE, DRAIN, EVAC) and its timers."""

    def setup(self):
        cx = self.ctx
        w = cx.w; M = cx.M
        self.st = np.full(M, OFF); self.t_ready = np.zeros(M); self.t_close = np.zeros(M); self.filling = np.zeros(M, bool)
        self.t_off = np.full(M, -np.inf)                           # when a UPF emptied (release overhead)
        init = np.asarray(cx.controller.initial(w), bool)
        if cx.start is not None and not hasattr(cx.controller, "plan"):   # sized to the start state at the run's target
            from .start import serving_at_start
            init = serving_at_start(w, cx.start[1], float(getattr(cx.controller, "target", None) or cx.life.target))
        if w.site_slots is not None:                               # never start beyond a site's usable slots
            for s_ in range(int(w.upf_site.max()) + 1):
                init[np.where(w.upf_site == s_)[0][int(w.site_slots[s_]):]] = False
        self.st[init] = SERVE
        self.accept = self.st == SERVE                             # UPFs open to new sessions
        self.powered = self.st != OFF


class Lifecycle(Part):
    """The lifecycle procedure shared by all policies: fill a newly serving UPF, drain and evacuate a closing one."""
    uses = ('plant', 'pool', 'migration', 'reports', 'placer', 'rec')

    def setup(self):
        self.n_refused = 0                                         # scale-ins refused (measured window)
        self.drain_s = []  # time from close-to-arrivals to power-off, per scale-in

    def fmove(self, c, j, k, q, pool="any"):
        """Fill-assist move of up to q class-c sessions from donor j towards new UPF k: a migration, or with
        life.fill_release a release of q sessions from j, re-established through the SMF's placement (which may
        put some back on j). Same per-source and global budgets either way."""
        cx = self.ctx
        if not cx.life.fill_release:
            return self.migration.move(c, j, k, q, pool)
        q = int(min(q, self.plant.nb[c, j].sum(), self.migration.src_left[j], self.migration.glob_left[0]))
        if q <= 0:
            return 0
        pk = self.plant.take(c, j, q, pool); self.migration.src_left[j] -= q; self.migration.glob_left[0] -= q
        rel = np.zeros((self.plant.nb.shape[0], self.plant.nb.shape[2]), self.plant.nb.dtype)  # [IF:S8] release, re-establish
        rel[c] = pk.sum(0) if cx.rep else pk                                  # (new, unreported sessions)
        acc_ = self.pool.st == SERVE
        self.placer.place(rel, lambda kk: ((self.reports.est_load(self.plant.counts())
                                            if (cx.rep and self.reports.ps_rep is not None)
                                            else self.plant.load_of(self.plant.counts())),
                                           self.plant.counts().sum(0).astype(float)), acc_,
                          uload=self.reports.unit_rep if cx.rep else _unit(cx.w, self.plant.m_eff * cx.kq))
        return q

    def fill_from(self, p, j, q, rate, load_cap=None):
        """Fill-assist: move up to q sessions from donor p into new UPF j. life.fill_pick:
        "random" -- a blind draw over p's eligible sessions (the SMF does not inspect types); "heavy" -- first the
        identifiable sessions (reported ones in report mode) of the types with the highest reported rate `rate`,
        then at random. load_cap (load rule): the UpfOI points this donor should hand over; heavy picks count each
        session at its reported type's rate, and the random remainder at the donor's mean per session, so both
        choices move the same estimated load. Returns the number moved."""
        cx = self.ctx
        n_ = self.plant.counts()
        cls_ = np.where((n_[:, p] > 0) & cx.w.elig[:, j])[0]
        q = int(min(q, n_[cls_, p].sum(), self.migration.src_left[p], self.migration.glob_left[0]))
        moved = 0
        if q <= 0:
            return 0
        u_ = 100.0 * (cx.W_S / cx.w.s_cap[j] + cx.W_T * rate * cx.kq / cx.w.t_cap[j])  # (C,) per-session load estimate
        left_load = np.inf if load_cap is None else float(load_cap)
        if cx.life.fill_pick in ("heavy", "light"):
            avail = (n_ - self.plant.unreported())[cls_, p] if cx.rep else n_[cls_, p]
            if cx.life.fill_pick == "light" and load_cap is not None:   # light sessions: the load, not the mean-load
                q = int(min(n_[cls_, p].sum(), self.migration.src_left[p], self.migration.glob_left[0]))  # the load cap binds, not the count
            order = np.argsort(-rate[cls_] if cx.life.fill_pick == "heavy" else rate[cls_], kind="stable")
            for i in order:
                k_ = int(min(q - moved, avail[i], np.floor(left_load / max(u_[cls_[i]], 1e-12))))
                if k_ <= 0:
                    continue
                self.migration.xcount[0] = 0
                mvq = self.fmove(cls_[i], p, j, k_, pool="rep" if cx.rep else "any")
                moved += mvq; left_load -= mvq * u_[cls_[i]]
                if self.clock.meas_on:
                    self.migration.mig["fill"] += mvq; self.migration.mig_x["fill"] += self.migration.xcount[0]
                if moved >= q or left_load <= 0:
                    return moved
            n_ = self.plant.counts()
            if load_cap is not None:                           # the rest at the donor's mean load per session
                mean_u = float((u_[cls_] * n_[cls_, p]).sum() / max(n_[cls_, p].sum(), 1))
                q = moved + int(min(q - moved, np.floor(left_load / max(mean_u, 1e-12))))
        left = int(min(q - moved, n_[cls_, p].sum()))
        if left > 0:
            for c, qc in zip(cls_, cx.rm.multivariate_hypergeometric(n_[cls_, p], left)):
                if qc <= 0:
                    continue
                self.migration.xcount[0] = 0
                mvq = self.fmove(c, p, j, int(qc))
                moved += mvq
                if self.clock.meas_on:
                    self.migration.mig["fill"] += mvq; self.migration.mig_x["fill"] += self.migration.xcount[0]
        return moved

    def transitions(self):
        """Start of a step: UPFs that finished booting start serving; a draining UPF whose drain ended is evacuated
        (or its sessions released, in the standards-only lifecycle); an empty one powers off."""
        cx = self.ctx
        for j in np.where((self.pool.st == BOOT) & (self.clock.t >= self.pool.t_ready))[0]:
            self.pool.st[j] = SERVE; self.pool.filling[j] = cx.life.fill_assist
        self.plant.n = self.plant.counts()
        for j in np.where(self.pool.st == DRAIN)[0]:
            if self.plant.n[:, j].sum() <= cx.life.theta_d or self.clock.t - self.pool.t_close[j] >= cx.life.T_d:  # [IF:S7] drain ends
                self.pool.st[j] = EVAC
        self.pool.accept = self.pool.st == SERVE
        self.plant.load = self.plant.load_of(self.plant.n)
        # the load evacuation and release act on
        evl = self.reports.est_load(self.plant.n) if (cx.rep and self.reports.ps_rep is not None) else self.plant.load
        for j in np.where(self.pool.st == EVAC)[0]:                       # [IF:I3b] evacuation
            if cx.life.evac_release:                               # [IF:S8] standards-only: release instead
                mv, stuck = 0, int(self.plant.counts()[:, j].sum())
            else:
                self.migration.xcount[0] = 0
                mv, stuck = self.migration.waterfill(j, cx.life.mu * cx.w.dt, evl, self.pool.accept)
                if self.clock.meas_on:
                    self.migration.mig_x["evac"] += self.migration.xcount[0]
            if self.clock.meas_on:
                self.migration.mig["evac"] += mv
            if stuck and mv == 0 and self.plant.counts()[:, j].sum() == stuck:
                # nothing eligible to receive: release (session re-establishment), re-arrive elsewhere [IF:S8]
                rel = self.plant.nb[:, j].copy(); self.plant.nb[:, j] = 0
                if cx.rep:
                    self.plant.ur[:, :, j] = 0
                if self.clock.meas_on:
                    self.migration.mig["forced"] += int(rel.sum())
                # uload: the view is updated per placed chunk, as for ordinary arrivals; without it every chunk of
                # the released stock saw the same frozen load and herded onto one peer
                self.rec.blocked += self.placer.place(rel, lambda k: (evl, self.plant.counts().sum(0).astype(float)), self.pool.accept,
                                 uload=self.reports.unit_rep if cx.rep else _unit(cx.w, self.plant.m_eff * cx.kq))
            if self.plant.counts()[:, j].sum() == 0:
                self.pool.st[j] = OFF; self.pool.t_off[j] = self.clock.t
                if self.clock.meas_on:
                    self.drain_s.append(self.clock.t - self.pool.t_close[j])

    def fill_assist(self, mh_obs):
        """Fill-assist: bring newly serving UPFs up to their site's mean load (or count), from the peers above it."""
        cx = self.ctx
        # [IF:I3a] fill-assist: bring newly serving UPFs up to the site's mean LOAD. Donors are the peers above the mean
        # load, in proportion to their excess; each donor gives sessions in its own class mix, as many as carry its
        # share at its mean load per session. (Until 2026-11-09 this balanced session COUNTS, which left a UPF
        # holding fewer but heavier sessions untouched: it then overloaded when activity rose, e.g. in the rush.)
        self.plant.n = self.plant.counts()
        ul = 100.0 * (cx.W_S / cx.w.s_cap[None, :] + cx.W_T * (self.plant.m_eff * cx.kq)[:, None] / cx.w.t_cap[None, :])  # expected, per session
        for j in (np.where(self.pool.filling & self.pool.accept)[0] if cx.life.fill_rule == "count" else []):
            # naive rule (before 2026-11-09): fill to the site's mean session COUNT, from peers above it
            peers = np.where((cx.w.upf_site == cx.w.upf_site[j]) & self.pool.accept)[0]
            goal = self.plant.n[:, peers].sum() / len(peers)
            need = int(goal - self.plant.n[:, j].sum())
            if need <= 0:
                self.pool.filling[j] = False; continue
            budget = int(min(need, cx.life.mu * cx.epoch))
            srcs = [p for p in peers if p != j]
            excess = np.maximum(self.plant.n[:, srcs].sum(0) - goal, 0.0)
            if excess.sum() <= 0:
                self.pool.filling[j] = False; continue
            for p, q in zip(srcs, np.floor(budget * excess / excess.sum()).astype(int)):
                self.fill_from(p, j, int(q), mh_obs)
            self.plant.n = self.plant.counts()
        for j in (np.where(self.pool.filling & self.pool.accept)[0] if (cx.rep and cx.life.fill_rule == "load") else []):
            # report mode: loads from reports (per-session x exact count); donor sessions drawn at random
            peers = np.where((cx.w.upf_site == cx.w.upf_site[j]) & self.pool.accept)[0]
            Lall = self.reports.est_load(self.plant.n); Lp = Lall[peers]; goal = Lp.sum() / len(peers)
            need = goal - Lall[j]
            if need <= cx.FILL_TOL:
                self.pool.filling[j] = False; continue
            srcs = peers[peers != j]; Ls = Lall[srcs]
            excess = np.maximum(Ls - goal, 0.0)
            if excess.sum() <= 0:
                self.pool.filling[j] = False; continue
            sess = need * excess / excess.sum() / np.maximum(self.reports.ps_rep[srcs], 1e-12)
            budget = cx.life.mu * cx.epoch
            if sess.sum() > budget:
                sess *= budget / sess.sum()
            for p, q, lp in zip(srcs, np.floor(sess).astype(int), sess * self.reports.ps_rep[srcs]):
                self.fill_from(p, j, int(q), mh_obs, load_cap=lp if cx.life.fill_pick in ("heavy", "light") else None)
            self.plant.n = self.plant.counts()
        for j in (np.where(self.pool.filling & self.pool.accept)[0] if (not cx.rep and cx.life.fill_rule == "load") else []):
            peers = np.where((cx.w.upf_site == cx.w.upf_site[j]) & self.pool.accept)[0]
            Lp = (ul[:, peers] * self.plant.n[:, peers]).sum(0); goal = Lp.sum() / len(peers)
            need = goal - Lp[peers == j][0]
            if need <= cx.FILL_TOL:
                self.pool.filling[j] = False; continue
            srcs = [p for p in peers if p != j]
            Ls = Lp[peers != j]; ns = self.plant.n[:, srcs].sum(0).astype(float)
            excess = np.maximum(Ls - goal, 0.0)
            if excess.sum() <= 0:
                self.pool.filling[j] = False; continue
            sess = need * excess / excess.sum() / np.maximum(Ls / np.maximum(ns, 1.0), 1e-12)
            budget = cx.life.mu * cx.epoch                           # sources' shared budgets cap it further
            if sess.sum() > budget:
                sess *= budget / sess.sum()
            alloc = np.floor(sess).astype(int)
            for p, q, lp in zip(srcs, alloc, sess * Ls / np.maximum(ns, 1.0)):
                self.fill_from(p, j, int(q), mh_obs, load_cap=lp if cx.life.fill_pick in ("heavy", "light") else None)
            self.plant.n = self.plant.counts()

    def apply_counts(self, want, lm):
        """Apply the count controller's decision, per site: scale out (reuse a closing UPF, else boot one) or scale in
        (close the UPF with the fewest sessions whose load fits in the others' headroom; else refuse this epoch)."""
        cx = self.ctx
        tgt = getattr(cx.controller, "target", None) or getattr(cx.controller, "base_target", None) or cx.life.target
        for s_, d in want.items():
            slots = np.where(cx.w.upf_site == s_)[0]
            usable = slots[: int(cx.w.site_slots[s_])] if cx.w.site_slots is not None else slots
            serving = [j for j in slots if self.pool.st[j] == SERVE]
            booting = [j for j in slots if self.pool.st[j] == BOOT]
            closing = [j for j in slots if self.pool.st[j] in (DRAIN, EVAC)]
            if d > len(serving) + len(booting):
                need = d - len(serving) - len(booting)
                for j in sorted(closing, key=lambda j: -self.plant.n[:, j].sum())[:need]:   # reuse: no spin-up
                    self.pool.st[j] = SERVE; need -= 1
                    if self.clock.meas_on:
                        self.rec.ev["reuse"] += 1
                for j in [j for j in usable if self.pool.st[j] == OFF][:need]:
                    self.pool.st[j] = BOOT; self.pool.t_ready[j] = self.clock.t + cx.spinup
                    if self.clock.meas_on:
                        self.rec.ev["scale_out"] += 1
            elif d < len(serving) and not booting and len(serving) > 1:
                # victim: fewest sessions among UPFs whose load fits in the rest of the site's headroom
                # below the controller's target (water-filling then keeps every receiver <= target);
                # if none fits, the scale-in is refused this epoch (formulation section 6, step 1)
                jv = None
                for j in sorted(serving, key=lambda j: self.plant.n[:, j].sum()):
                    rest = [r for r in serving if r != j]
                    if lm[j] <= np.maximum(tgt - lm[rest], 0.0).sum():
                        jv = j; break
                if jv is None:
                    self.n_refused += int(self.clock.meas_on)               # [IF:I3c] scale-in refused
                else:
                    self.pool.st[jv] = DRAIN; self.pool.t_close[jv] = self.clock.t; self.pool.filling[jv] = False  # [IF:S7] closed to arrivals
        self.pool.accept = self.pool.st == SERVE; self.pool.powered = self.pool.st != OFF
