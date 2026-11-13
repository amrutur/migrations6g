"""Joint placement x instance-count simulator (v4): docs/joint_formulation.md on the demand plant.

Differences from the v3 session-level simulator (studies/upfsel_sim.py), which stays as the regime-study record:
  * demand comes from `upfsim.demand` (docs/demand_model.md): parametric daily profile (peak/trough R),
    count share beta, bimodal dwell (exact survival), lognormal heaviness bins, per-locality activity noise;
  * per-UPF state is n[c, j, b] (hidden class = visible class x heaviness type; b = dwell branch);
  * one shared lifecycle procedure (formulation section 6) for every policy combination:
      scale-out  boot L, then serve; optional fill-assist migration into the new UPF (rate-limited);
      scale-in   victim = fewest sessions; closed to arrivals; drain by attrition until <= theta_d sessions or
                 T_d elapsed; then evacuate at mu_mig sessions/s, water-filling over receivers' headroom;
                 power off when empty; a draining UPF is reused (no spin-up) if the controller scales back up;
  * energy is charged on POWERED instances (booting + serving + draining);
  * migrations are counted separately: routine (placement policy), fill-assist, evacuation, forced.
v3's on/off burst model (per-UPF Gaussian superposition of on/off sessions) is kept.

Placement = SMF configuration + advisory planner (upfsim.smf, upfsim.placement); count controllers in upfsim.count.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass

import numpy as np

from . import solvelog
from .constants import BOOT, DRAIN, EVAC, OFF, SERVE
from .demand import DemandPlant
from .obs import Obs
from .placement import Placement, _unit
from .smf import SMF
from .world import World4

FILL_TOL = 0.5                   # fill-assist stops when the new UPF is within this many UpfOI points of the mean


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
    fill_assist: bool = True      # migrate into a newly serving UPF up to the site's mean LOAD (from above-mean-load peers)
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


@dataclass
class Out4:
    policy: str
    ctrl: str
    worst: np.ndarray
    over100: float
    over60: float
    above60: float               # share of (UPF, step) pairs with UpfOI > 60 (formulation section 7)
    qos_viol: float
    blocked: float
    inst_h: float                 # powered instance-hours (post warm-up)
    mig: dict                     # per kind: total migrated sessions (post warm-up)
    sess_mean: float
    drain_s: list                 # time from close-to-arrivals to power-off, per completed scale-in
    wall: float
    mig_x: dict = None            # cross-site subset of mig, per kind (item 12)

    def _ev(self, k):
        return getattr(self, "events", {}).get(k)

    def kpis(self):
        hours = max(len(self.worst), 1)
        per_sess_day = {k: v / max(self.sess_mean, 1.0) for k, v in self.mig.items()}
        days = self._days
        return dict(policy=self.policy, ctrl=self.ctrl, p99=float(np.percentile(self.worst, 99)),
                    peak=float(self.worst.max()), over100=self.over100, over60=self.over60, above60=self.above60,
                    qos_viol=self.qos_viol, blocked=self.blocked, inst_h=self.inst_h,
                    cap_h=getattr(self, 'cap_h', None),     # capacity-weighted instance-hours (= inst_h if uniform)
                    routine_requested=getattr(self, 'routine_requested', None),   # vs mig_total["routine"]: clipping
                    routine_blind=getattr(self, 'routine_blind', None),   # routine moves of unreported sessions [all, cross]
                    n_scale_out=self._ev("scale_out"), n_reuse=self._ev("reuse"),
                    drain_departures=self._ev("drain_departures"),
                    exposure={str(k): float(np.mean(self.worst > k)) for k in (50, 60, 70, 85, 100)},
                    sat_time=self._ev("sat_steps") / max(self._ev("steps") or 1, 1),
                    sat_pairs=self._ev("sat_pairs") / max(self._ev("pairs") or 1, 1),
                    mig_per_sess_day={k: v / days for k, v in per_sess_day.items()},
                    mig_total=self.mig, drain_s_mean=float(np.mean(self.drain_s)) if self.drain_s else None,
                    n_scale_in=len(self.drain_s), n_refused=getattr(self, 'n_refused', 0),
                    solver=getattr(self, 'solver', {}),
                    max_src_out_epoch=getattr(self, 'max_src_out', 0.0), wall=self.wall,
                    mig_x_total=self.mig_x,
                    mig_x_per_sess_day={k: v / max(self.sess_mean, 1.0) / days for k, v in (self.mig_x or {}).items()})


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


def simulate4(w: World4, policy: Placement, controller, *, life: Life = Life(), K=1, tau=0.0, epoch=60.0, seed=0,
              retries=2, qos_thr=85.0, max_chunks=400, spinup=120.0, record=None,
              obs_mode="oracle", d_u=0.0, obs_err=0.0, debug=None, trace=None, trace_detail=None) -> Out4:
    """record: optional list; each measured step appends the per-visible-class load (UpfOI units of one UPF,
    summed over UPFs) -- the realised demand the offline bound (studies/joint_bound.py) is solved on.

    obs_mode: "oracle" reproduces the v4 information structure, in which the SMF view,
    fill-assist and evacuation read each session's hidden heaviness type and the plant's current activity, and
    planners see exact per-type counts. "report": decisions use only what the network reports --
      * SMF view: a placed session adds its visible class's mean per-session load from the last usage reports;
      * planners: exact session counts per visible class, but the heaviness-type mix per (class, UPF) only as it
        was d_u seconds ago (usage-report delay); sessions newer than that count at the prior mix. Planner moves
        are applied as a delta from that belief, clipped to the sessions that exist;
      * fill-assist and evacuation: per-UPF load = reported per-session load (last epoch) x exact session count;
        fill-assist draws donor sessions at random (blind to type);
      * obs_err: multiplicative log-normal error (sd obs_err) on every reported per-UPF load and class rate.
    debug: optional list; each epoch appends dict(t, n=true type counts, n_obs=what the planner was shown).
    trace: optional list; each measured step appends (t, worst-UPF UpfOI, serving UPFs per site) -- the rush series.
    trace_detail: optional list; at each measured epoch boundary appends a dict of per-UPF arrays: state, sessions,
    sessions of each visible class's heaviest type, and UpfOI split into the session term, the mean-throughput term
    (sessions x their types' mean rate) and the burst remainder (diagnostic for the fill trace)."""
    t0w = _time.perf_counter()
    solvelog.reset()
    W_S, W_T = w.w_s, w.w_t                                    # UpfOI weights of this world (config: upfoi)
    cpu = getattr(w, "cpu_int", None)                          # (C,) CPU per unit throughput (packet-size mix)
    cpu = np.ones(w.C) if cpu is None else np.asarray(cpu, float)
    FILL_TOL = life.fill_tol
    plant = DemandPlant(w.spec, seed=seed)                     # demand randomness (policy-independent)
    rb = np.random.default_rng(seed + 7)                       # on/off bursts
    rh = np.random.default_rng(seed + 2)                       # sibling / branch draws in placement
    rm = np.random.default_rng(seed + 3)                       # migration draws
    # placement = SMF configuration + advisory planner (upfsim.smf); a count controller may also advise (MPC-J)
    smf = SMF(policy.smf); smf.reset(w, np.random.default_rng(seed + 1), K)
    planner = policy.planner; planner.reset(w, np.random.default_rng(seed + 5), K)
    adviser = controller if hasattr(controller, "advisory") else None
    if adviser is not None:
        adviser.reset(w, np.random.default_rng(seed + 6), K)
    smf.apply(planner.initial())
    C, M, V = w.C, w.M, w.V
    KH = len(w.spec.heaviness.p); B = len(w.spec.dwell.q)
    sib = [np.where(w.vis == v)[0] for v in range(V)]
    vi = np.arange(V)
    surv = plant.survive_prob()
    a_b = np.exp(-w.dt / w.tcorr)
    xi = rb.standard_normal((C, M))
    nb = np.zeros((C, M, B), np.int64)
    st = np.full(M, OFF); t_ready = np.zeros(M); t_close = np.zeros(M); filling = np.zeros(M, bool)
    t_off = np.full(M, -np.inf)                                # when a UPF emptied (release overhead)
    src_left = np.full(M, life.mu * epoch)                     # per-source migration budget, this epoch
    recv_cap = np.inf if life.mu_recv is None else life.mu_recv * epoch
    recv_left = np.full(M, recv_cap)                           # per-receiver migration budget, this epoch
    glob_left = [np.inf if life.mu_global is None else life.mu_global * epoch]
    n_refused = 0; max_src_out = 0.0
    init = np.asarray(controller.initial(w), bool)
    if w.site_slots is not None:                               # never start beyond a site's usable slots
        for s_ in range(int(w.upf_site.max()) + 1):
            init[np.where(w.upf_site == s_)[0][int(w.site_slots[s_]):]] = False
    st[init] = SERVE
    mig = dict(routine=0, fill=0, evac=0, forced=0); drain_s = []
    mig_req = [0]                                              # routine moves requested (before rate limits)
    blind_mv = [0, 0]; blind_acc = [0, 0]                      # routine moves drawn blind (all, cross-site): epoch, measured
    ev = dict(scale_out=0, reuse=0, drain_departures=0, sat_steps=0, sat_pairs=0)   # instrumentation (measured span)
    mig_x = dict(routine=0, fill=0, evac=0)                    # cross-site subset (counted, never acted on)
    xcount = [0]                                               # cross-site sessions moved by move() since reset
    worst = []; over100 = 0; above60 = 0; nmeas = 0; crit_time = 0.0; crit_bad = 0.0; blocked = 0; requests = 0
    inst_s = 0.0; sess_acc = 0.0; nsess = 0
    capw = w.t_cap / w.t_cap.min()                             # capacity weight: 1 = a standard UPF (mixed fleet: 2)
    cap_s = 0.0                                                # capacity-weighted powered instance-seconds
    imb_acc = np.zeros(4)                                      # load gap, session-term gap, thr-term gap, count
    acc_thr = np.zeros((C, M)); acc_thr2 = np.zeros((C, M)); acc_n = np.zeros((C, M)); acc_k = 0
    acc_load = np.zeros(M); arr_hist = []; arr_epoch = np.zeros(V)
    acc_ls = np.zeros(M); acc_lmax = np.zeros(M); ls_m = np.zeros(M); lmax_m = np.zeros(M)
    m_hat = w.m0.copy(); v_hat = w.s0 ** 2
    snap_load = np.zeros(M); snap_cnt = np.zeros(M); snap_t = -1e18; snap_thr = np.zeros(M)
    snap_r = np.full(M, np.nan)                                 # smoothed per-session throughput term (view_mode 'rate')
    own = [np.zeros((C, M), np.int64) for _ in range(K)]
    next_epoch = 0.0
    loc_s = loc_t = None; vs_ls = vs_lt = None
    u_unit = plant.unit_rate(0.0) / plant.r_bar                 # activity * noise per visible class (mean 1)
    rep = obs_mode == "report"
    kq = np.ones(C) if rep else cpu                            # intensity a planner uses: profiled average (report)
    T_h = getattr(w, "heaviness_redraw_s", None)                # mean time a session keeps its heaviness type
    redraw_p = 0.0 if not T_h else 1.0 - np.exp(-w.dt / T_h)
    rr = np.random.default_rng(seed + 13)                      # heaviness re-draws (only used if enabled)
    if obs_mode not in ("oracle", "report"):
        raise ValueError(obs_mode)
    ro = np.random.default_rng(seed + 11)                      # observation error (report mode only)
    prior = np.zeros(C)                                        # heaviness-type share within its visible class
    for v in range(V):
        prior[sib[v]] = w.spec.heaviness.p
    m_vis = np.array([(prior[s] * w.m0[s]).sum() for s in sib])   # reported per-session rate per visible class
    def unit_of(mv):                                           # (C, M) per-session UpfOI at the class mean rate
        return 100.0 * (W_S / w.s_cap[None, :] + W_T * mv[w.vis][:, None] / w.t_cap[None, :])
    unit_rep = unit_of(m_vis)
    ps_rep = None                                              # (M,) reported per-session load, last epoch
    # [IF:S4] report mode: which sessions have been classified by a usage report. Sessions
    # arrive unreported, in a cohort per epoch (a ring of QU slots); at each epoch boundary the cohort that is QU
    # epochs old becomes reported (every member at least d_u old). d_u = 0: everything is reported at the boundary
    # before planners act. d_u >= the run: nothing is ever reported. A moved session keeps its status; a session
    # set up again (release, forced re-establishment) or whose heaviness changes is a new, unreported one.
    never_rep = rep and d_u >= w.duration
    QU = (1 if never_rep else int(np.ceil(d_u / epoch - 1e-9)) + 1) if rep else 0
    ur = np.zeros((QU, C, M, B), np.int64) if rep else None    # unreported sessions per cohort (true type)
    ucur = [0]                                                 # the cohort receiving this epoch's arrivals
    usage_q = []                                               # (t, usage-derived aggregates), delivered after d_u
    usage_last = [None]                                        # the latest delivered entry
    mv_types = np.zeros(C, np.int64)                           # routine moves this epoch by true type (debug)
    mv_types_x = np.zeros(C, np.int64)                         # the cross-site ones (debug)
    def noise(shape):
        return np.exp(obs_err * ro.standard_normal(shape) - 0.5 * obs_err ** 2) if obs_err > 0 else 1.0

    def counts():
        return nb.sum(2)

    def throughput(n):
        f = u_unit[w.vis]
        thr = n * (w.m0 * f)[:, None] + np.sqrt(n) * (w.s0 * f)[:, None] * xi
        return np.maximum(thr, 0.0), w.m0 * f

    def load_of(n):
        thr, _ = throughput(n)
        return 100.0 * (W_S * n.sum(0) / w.s_cap + W_T * (cpu[:, None] * thr).sum(0) / w.t_cap)

    def est_load(n):
        """Report mode: per-UPF load as the network sees it -- reported per-session load x exact session count."""
        return n.sum(0) * ps_rep

    def unreported():
        """(C, M) unreported sessions per true type (report mode)."""
        return ur.sum(axis=(0, 3))

    def belief():                                              # [IF:S4] usage reports, delayed d_u
        """Report mode: what a planner is shown. Returns (n_obs, R, U): n_obs (C, M) = reported sessions by their
        reported type R, plus each visible class's unreported sessions spread over its types at the prior mix
        (largest remainder); U (C, M) is the true type split of the unreported ones (never shown to a planner)."""
        U = unreported(); R = counts() - U
        out = R.copy()
        for v in range(V):
            cs = sib[v]; tot = U[cs].sum(0)
            if not tot.any():
                continue
            exp_ = tot[None, :] * (prior[cs] / prior[cs].sum())[:, None]
            fl = np.floor(exp_ + 1e-9).astype(np.int64)
            r = (tot - fl.sum(0)).astype(int)
            for j in np.where(r > 0)[0]:
                fl[np.argsort(-(exp_[:, j] - fl[:, j]), kind="stable")[: r[j]], j] += 1
            out[cs] += fl
        return out, R, U

    def take(c, j, q, pool="any"):
        """Remove q sessions of true type c from UPF j and return them as a packet. Oracle mode: the (B,) branch
        counts. Report mode: (QU + 1, B), row 0 reported, rows 1.. the unreported cohorts, so the sessions keep their
        status when put elsewhere. pool: "any" (uniform over all of j's type-c sessions), "rep" (reported only),
        "unrep" (unreported only)."""
        if not rep:
            br = rm.multivariate_hypergeometric(nb[c, j], q); nb[c, j] -= br
            return br
        Uc = ur[:, c, j, :]
        G = np.vstack([(nb[c, j] - Uc.sum(0))[None, :], Uc])
        if pool == "rep":
            G[1:] = 0
        elif pool == "unrep":
            G[0] = 0
        pk = rm.multivariate_hypergeometric(G.ravel(), q).reshape(G.shape)
        nb[c, j] -= pk.sum(0); ur[:, c, j, :] -= pk[1:]
        return pk

    def put(c, k, pk):
        """Add a packet from take() to UPF k."""
        if not rep:
            nb[c, k] += pk
            return
        nb[c, k] += pk.sum(0); ur[:, c, k, :] += pk[1:]

    def split(pk, q):
        """Draw q sessions out of packet pk without replacement: returns (part, rest)."""
        part = rm.multivariate_hypergeometric(pk.ravel(), int(q)).reshape(pk.shape)
        return part, pk - part

    def move(c, j, k, q, pool="any"):                          # [IF:I2] intra-site (A2), [IF:S9] cross-site
        """Move up to q sessions of hidden class c from UPF j to k (branch mix drawn without replacement from
        j's content), within j's remaining per-source budget and the global budget."""
        q = int(min(q, nb[c, j].sum(), src_left[j], glob_left[0], recv_left[k]))
        if q <= 0:
            return 0
        put(c, k, take(c, j, q, pool))
        src_left[j] -= q; glob_left[0] -= q; recv_left[k] -= q
        if w.upf_site[j] != w.upf_site[k]:
            xcount[0] += q
        return q

    def fmove(c, j, k, q, pool="any"):
        """Fill-assist move of up to q class-c sessions from donor j towards new UPF k: a migration, or with
        life.fill_release a release of q sessions from j, re-established through the SMF's placement (which may
        put some back on j). Same per-source and global budgets either way."""
        if not life.fill_release:
            return move(c, j, k, q, pool)
        q = int(min(q, nb[c, j].sum(), src_left[j], glob_left[0]))
        if q <= 0:
            return 0
        pk = take(c, j, q, pool); src_left[j] -= q; glob_left[0] -= q
        rel = np.zeros((nb.shape[0], nb.shape[2]), nb.dtype)               # [IF:S8] release, re-establish
        rel[c] = pk.sum(0) if rep else pk                                  # (new, unreported sessions)
        acc_ = st == SERVE
        place(rel, lambda kk: ((est_load(counts()) if (rep and ps_rep is not None) else load_of(counts())),
                               counts().sum(0).astype(float)), acc_,
              uload=unit_rep if rep else _unit(w, m_eff * kq))
        return q

    def fill_from(p, j, q, rate, load_cap=None):
        """Fill-assist: move up to q sessions from donor p into new UPF j. life.fill_pick:
        "random" -- a blind draw over p's eligible sessions (the SMF does not inspect types); "heavy" -- first the
        identifiable sessions (reported ones in report mode) of the types with the highest reported rate `rate`,
        then at random. load_cap (load rule): the UpfOI points this donor should hand over; heavy picks count each
        session at its reported type's rate, and the random remainder at the donor's mean per session, so both
        choices move the same estimated load. Returns the number moved."""
        n_ = counts()
        cls_ = np.where((n_[:, p] > 0) & w.elig[:, j])[0]
        q = int(min(q, n_[cls_, p].sum(), src_left[p], glob_left[0]))
        moved = 0
        if q <= 0:
            return 0
        u_ = 100.0 * (W_S / w.s_cap[j] + W_T * rate * kq / w.t_cap[j])       # (C,) per-session load estimate
        left_load = np.inf if load_cap is None else float(load_cap)
        if life.fill_pick in ("heavy", "light"):
            avail = (n_ - unreported())[cls_, p] if rep else n_[cls_, p]
            if life.fill_pick == "light" and load_cap is not None:   # light sessions: the load, not the mean-load
                q = int(min(n_[cls_, p].sum(), src_left[p], glob_left[0]))   # the load cap binds, not the count
            order = np.argsort(-rate[cls_] if life.fill_pick == "heavy" else rate[cls_], kind="stable")
            for i in order:
                k_ = int(min(q - moved, avail[i], np.floor(left_load / max(u_[cls_[i]], 1e-12))))
                if k_ <= 0:
                    continue
                xcount[0] = 0
                mvq = fmove(cls_[i], p, j, k_, pool="rep" if rep else "any")
                moved += mvq; left_load -= mvq * u_[cls_[i]]
                if meas_on:
                    mig["fill"] += mvq; mig_x["fill"] += xcount[0]
                if moved >= q or left_load <= 0:
                    return moved
            n_ = counts()
            if load_cap is not None:                           # the rest at the donor's mean load per session
                mean_u = float((u_[cls_] * n_[cls_, p]).sum() / max(n_[cls_, p].sum(), 1))
                q = moved + int(min(q - moved, np.floor(left_load / max(mean_u, 1e-12))))
        left = int(min(q - moved, n_[cls_, p].sum()))
        if left > 0:
            for c, qc in zip(cls_, rm.multivariate_hypergeometric(n_[cls_, p], left)):
                if qc <= 0:
                    continue
                xcount[0] = 0
                mvq = fmove(c, p, j, int(qc))
                moved += mvq
                if meas_on:
                    mig["fill"] += mvq; mig_x["fill"] += xcount[0]
        return moved

    def execute_report(d):                                     # [IF:I1] routine moves, report mode
        """Execute a budget-clipped routine delta d (C, M), expressed in the planner's belief, on the true state. Per visible class v and source UPF j, the outflow requested of type c is served from
        j's REPORTED type-c sessions first; what the belief attributed to unreported sessions is drawn blind from
        j's unreported class-v sessions (their true types are not inspected). Receivers: reported sessions of type c
        go to the UPFs that asked for type c; blind ones to the UPFs with class-v demand left; within the source's
        site first. A source's blind sessions are pooled across true types and each receiver gets a uniform draw
        from the pool, so where a blind session goes does not depend on its hidden type.
        Each moved session keeps its status. Returns the number moved."""
        moved = 0
        U = unreported()

        for v in range(V):
            cs = sib[v]; dv = d[cs]
            if not (dv < 0).any():
                continue
            need = np.maximum(dv, 0).astype(np.int64)          # (KH, M) inflow requested per planned type
            typed, blind = [], []                              # typed: (type index, source, packet); blind: (source, pool)
            for j in np.where((dv < 0).any(0))[0]:
                out = np.maximum(-dv[:, j], 0)
                Rj = counts()[cs, j] - U[cs, j]
                rem = 0
                for i, c in enumerate(cs):
                    r = int(min(out[i], Rj[i]))
                    if r > 0:
                        typed.append((i, j, take(c, j, r, pool="rep")))
                    rem += int(out[i] - r)
                q = int(min(rem, U[cs, j].sum()))
                if q > 0:
                    P = None                                   # (KH, QU + 1, B) pooled blind packet
                    for i, qi in enumerate(rm.multivariate_hypergeometric(U[cs, j], q)):
                        pk = take(cs[i], j, int(qi), pool="unrep") if qi > 0 else None
                        if P is None:
                            P = np.zeros((len(cs),) + (pk.shape if pk is not None else (QU + 1, B)), np.int64)
                        if pk is not None:
                            P[i] = pk
                    blind.append((j, P))
            for i, j, pk in typed:
                left = int(pk.sum())
                for k, a, same in route_receivers(need[i], w.upf_site, j, left):
                    part, pk = split(pk, a)
                    put(cs[i], k, part); left -= a; moved += a
                    mv_types[cs[i]] += a; need[i, k] -= a
                    if not same:
                        xcount[0] += a; mv_types_x[cs[i]] += a
                if left > 0:                                   # no receiver left (rounding): back to the source
                    put(cs[i], j, pk)
                    src_left[j] += left; glob_left[0] += left
            for j, P in blind:
                left = int(P.sum())
                plan = route_receivers(need.sum(0), w.upf_site, j, left)
                parts, P = deal_blind(P, [a for _, a, _ in plan], rm)   # uniform over the pool: blind to type
                for (k, a, same), part in zip(plan, parts):
                    for i in range(len(cs)):
                        if part[i].any():
                            put(cs[i], k, part[i]); mv_types[cs[i]] += int(part[i].sum())
                    left -= a; moved += a
                    blind_mv[0] += a
                    if not same:
                        xcount[0] += a; blind_mv[1] += a
                        mv_types_x[cs] += part.reshape(len(cs), -1).sum(1)
                    for ii in np.argsort(-need[:, k], kind="stable"):   # blind arrivals fill planned types
                        t_ = int(min(a, need[ii, k])); need[ii, k] -= t_; a -= t_
                        if a <= 0:
                            break
                if left > 0:
                    for i in range(len(cs)):
                        if P[i].any():
                            put(cs[i], j, P[i])
                    src_left[j] += left; glob_left[0] += left
        return moved

    def reconcile(n_old, n_new):
        """Apply a policy's migrations (edits to the (C, M) count view) to the branch-resolved state, clipped to
        the per-source and global budgets (outflow scaled down per source; inflow scaled per class to match)."""
        d = (n_new - n_old).astype(np.int64)
        out = np.maximum(-d, 0).sum(0).astype(float)
        f = np.where(out > 0, np.minimum(1.0, src_left / np.maximum(out, 1.0)), 1.0)
        if out.sum() > 0:
            f = f * min(1.0, glob_left[0] / max((out * f).sum(), 1.0))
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
        if np.isfinite(recv_cap):                              # receivers: cap inflow, then match outflow per class
            pos = np.maximum(d, 0); neg = np.maximum(-d, 0)
            for j in np.where(pos.sum(0) > recv_left)[0]:
                sc = pos[:, j] * (max(recv_left[j], 0) / pos[:, j].sum()); fl = np.floor(sc).astype(np.int64)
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
            recv_left[:] -= pos.sum(0)
        src_left[:] -= np.maximum(-d, 0).sum(0); glob_left[0] -= float(np.maximum(-d, 0).sum())
        if rep:
            return execute_report(d)
        moved = 0
        nS_ = int(w.upf_site.max()) + 1
        for c in np.where(np.abs(d).sum(1) > 0)[0]:
            # cross-site moves = the minimum the edit implies: per site, net outflow of class c
            net = np.bincount(w.upf_site, weights=-d[c].astype(float), minlength=nS_)
            xcount[0] += int(np.maximum(net, 0).sum())
            if life.site_first_reconcile:
                rest = np.zeros(B, np.int64)               # unmatched outflow, pooled across sites
                need = {}
                for s_ in range(nS_):
                    pool = np.zeros(B, np.int64)
                    for j in np.where((d[c] < 0) & (w.upf_site == s_))[0]:
                        br = rm.multivariate_hypergeometric(nb[c, j], int(-d[c, j])); nb[c, j] -= br; pool += br
                    for j in np.where((d[c] > 0) & (w.upf_site == s_))[0]:
                        q = int(min(d[c, j], pool.sum()))
                        if q > 0:
                            br = rm.multivariate_hypergeometric(pool, q); nb[c, j] += br; pool -= br; moved += q
                        if d[c, j] > q:
                            need[j] = int(d[c, j] - q)
                    rest += pool
                for j, q in need.items():
                    br = rm.multivariate_hypergeometric(rest, q); nb[c, j] += br; rest -= br; moved += q
                continue
            pool = np.zeros(B, np.int64)
            for j in np.where(d[c] < 0)[0]:
                br = rm.multivariate_hypergeometric(nb[c, j], int(-d[c, j])); nb[c, j] -= br; pool += br
            for j in np.where(d[c] > 0)[0]:
                br = rm.multivariate_hypergeometric(pool, int(d[c, j])); nb[c, j] += br; pool -= br
                moved += int(d[c, j])
                mv_types[c] += int(d[c, j])
        return moved

    def waterfill(j, q, load, accept):
        """Evacuate up to q sessions from UPF j: per class proportional to content, receivers by headroom."""
        n = counts()
        cls = np.where(n[:, j] > 0)[0]
        if len(cls) == 0:
            return 0, 0
        tot = n[cls, j].sum(); q = int(min(q, tot))
        share = n[cls, j] * q / tot
        qc = np.floor(share).astype(int); rem = q - qc.sum()
        if rem > 0:
            qc[np.argsort(-(share - qc))[:rem]] += 1
        head = np.maximum(life.target - load, 0.0)
        moved = stuck = 0
        for c, qq in zip(cls, qc):
            if qq <= 0:
                continue
            R = np.where(w.elig[c] & accept)[0]; R = R[R != j]
            if life.evac_scope != "any":
                same = R[w.upf_site[R] == w.upf_site[j]]
                if life.evac_scope == "site_only" or (len(same) and head[same].sum() > 0):
                    R = same
            if len(R) == 0:
                stuck += int(qq); continue
            wts = head[R] if head[R].sum() > 0 else w.t_cap[R]
            alloc = rm.multinomial(qq, wts / wts.sum())
            for k, a in zip(R, alloc):
                moved += move(c, j, k, a)
        return moved, stuck

    def place(A_cb, view_fn, accept, uload=None, shared=False):
        """Place arrivals A_cb (C, B) through the policy (v3 chunking); branch mix drawn per placement.
        uload (C, M): per-session load; the SMF views are then built once per call and updated incrementally per
        placement (q sessions of c on j add uload[c, j] * q), instead of calling view_fn per chunk (same values up
        to floating-point summation order). shared: every placement updates every SMF's view (one common view)."""
        nonlocal requests
        A = A_cb.sum(1)
        Av = np.array([A[s].sum() for s in sib])
        tot = int(Av.sum())
        if tot == 0:
            return 0
        requests += tot
        unit = max(1, int(np.ceil(tot / max_chunks)))
        # Chunk compositions (hidden type x branch) for all chunks of the step at once: per visible class, shuffle its
        # arrivals and cut them into chunks -- the same law as drawing each chunk without replacement in turn.
        cls, sizes, comps = [], [], []
        for v in np.where(Av > 0)[0]:
            q = int(np.ceil(Av[v] / unit)); sz = np.full(q, unit); sz[-1] = Av[v] - unit * (q - 1)
            cs = sib[v]; ncb = A_cb[cs].size
            lab = rh.permutation(np.repeat(np.arange(ncb), A_cb[cs].ravel()))
            chunk = np.repeat(np.arange(q), sz)
            comp = np.bincount(chunk * ncb + lab, minlength=q * ncb).reshape(q, len(cs), B)
            cls += [v] * q; sizes += list(sz); comps += list(comp)
        order = rh.permutation(len(cls)); smf_of = rh.integers(0, K, len(cls))
        blk = 0
        views = None
        if uload is not None:
            views = [tuple(np.array(x, float) for x in view_fn(kk)) for kk in range(1 if shared else K)]
        for idx in order:
            v, sz, k = int(cls[idx]), int(sizes[idx]), int(smf_of[idx])
            view, vcnt = views[0 if shared else k] if views is not None else view_fn(k)
            cand = smf.choose(k, v, view, vcnt, accept, sz)
            if len(cand) == 0:                                 # no eligible serving UPF: the chunk is blocked
                blk += sz; smf.placed(k, v, None, sz); continue
            j = int(cand[0]); cs = sib[v]; comp = comps[idx]; qc = comp.sum(1)
            nb[cs, j] += comp; own[k][cs, j] += qc
            if rep:
                ur[ucur[0], cs, j] += comp                     # a new session is unreported
            if views is not None:
                view[j] += float(uload[cs, j] @ qc); vcnt[j] += sz
            smf.placed(k, v, j, sz)
        return blk

    # ---- initial stationary population, placed through the policy ----
    accept = st == SERVE
    n0 = np.zeros((C, B), np.int64)
    for v in range(V):
        n0[sib[v]] = plant.n[v]                                 # plant.n is (V, KH, B); sib[v] are v's types
    unit0 = unit_rep if rep else _unit(w, w.m0 * kq)
    obs0 = Obs(0.0, counts(), w.m0 * kq, w.s0 ** 2 * kq ** 2, np.array([n0[s].sum() for s in sib], float),
               np.zeros(M), np.zeros(M), accept.copy())
    adv0 = planner.plan(obs0, counts())
    if adv0 is not None:
        adv0.migrate = None                                    # nothing placed yet
    smf.apply(adv0, obs0.arr_hat)
    n_tmp = np.zeros((C, M), np.int64)
    place(n0, lambda k: ((unit0 * counts()).sum(0), counts().sum(0).astype(float)), accept, uload=unit0, shared=True)
    requests = 0; blocked = 0
    for o in own:
        o[:] = 0

    m_eff = w.m0.copy()                                         # per-class rate estimate until the first step sets it
    steps = int(w.duration / w.dt)
    for step in range(steps):
        t = step * w.dt
        meas_on = t >= w.warmup
        # ---- lifecycle transitions ----
        for j in np.where((st == BOOT) & (t >= t_ready))[0]:
            st[j] = SERVE; filling[j] = life.fill_assist
        n = counts()
        for j in np.where(st == DRAIN)[0]:
            if n[:, j].sum() <= life.theta_d or t - t_close[j] >= life.T_d:   # [IF:S7] drain ends
                st[j] = EVAC
        accept = st == SERVE
        load = load_of(n)
        evl = est_load(n) if (rep and ps_rep is not None) else load      # the load evacuation and release act on
        for j in np.where(st == EVAC)[0]:                       # [IF:I3b] evacuation
            if life.evac_release:                               # [IF:S8] standards-only: release instead
                mv, stuck = 0, int(counts()[:, j].sum())
            else:
                xcount[0] = 0
                mv, stuck = waterfill(j, life.mu * w.dt, evl, accept)
                if meas_on:
                    mig_x["evac"] += xcount[0]
            if meas_on:
                mig["evac"] += mv
            if stuck and mv == 0 and counts()[:, j].sum() == stuck:
                # nothing eligible to receive: release (session re-establishment), re-arrive elsewhere [IF:S8]
                rel = nb[:, j].copy(); nb[:, j] = 0
                if rep:
                    ur[:, :, j] = 0
                if meas_on:
                    mig["forced"] += int(rel.sum())
                # uload: the view is updated per placed chunk, as for ordinary arrivals; without it every chunk of
                # the released stock saw the same frozen load and herded onto one peer
                blocked += place(rel, lambda k: (evl, counts().sum(0).astype(float)), accept,
                                 uload=unit_rep if rep else _unit(w, m_eff * kq))
            if counts()[:, j].sum() == 0:
                st[j] = OFF; t_off[j] = t; drain_s.append(t - t_close[j]) if meas_on else None
        # ---- demand: survival, activity/noise, bursts ----
        dr_ = st == DRAIN
        before_ = int(nb[:, dr_].sum()) if (meas_on and dr_.any()) else 0
        if rep:                                                # memoryless: thin each status group alike
            Rg = rm.binomial(nb - ur.sum(0), surv[None, None, :])
            ur = rm.binomial(ur, surv[None, None, None, :])
            nb = Rg + ur.sum(0)
        else:
            nb = rm.binomial(nb, surv[None, None, :])
        if before_:
            ev["drain_departures"] += before_ - int(nb[:, dr_].sum())   # sessions that ended while their UPF drained
        if redraw_p > 0:                                       # heaviness persistence: some sessions re-draw their type
            for v in range(V):
                cs = sib[v]
                if rep:                                        # a re-drawn session is unclassified again
                    Rg = nb[cs] - ur[:, cs].sum(0)
                    oR = rr.binomial(Rg, redraw_p); oU = rr.binomial(ur[:, cs], redraw_p)
                    ur[:, cs] -= oU; nb[cs] -= oR + oU.sum(0)
                    tot_ = oR.sum(0) + oU.sum(axis=(0, 1))
                else:
                    out_ = rr.binomial(nb[cs], redraw_p)       # (KH, M, B) leaving their type
                    tot_ = out_.sum(0)                         # (M, B) re-drawn sessions per UPF and branch
                    nb[cs] -= out_
                if tot_.sum():
                    new_ = np.moveaxis(rr.multinomial(tot_, prior[cs] / prior[cs].sum()), -1, 0)
                    nb[cs] += new_
                    if rep:
                        ur[ucur[0], cs] += new_
        u_unit = plant.unit_rate(t, plant._noise_mult()) / plant.r_bar
        xi = a_b[:, None] * xi + np.sqrt(1 - a_b[:, None] ** 2) * rb.standard_normal((C, M))
        n = counts()
        thr, m_eff = throughput(n)
        load = 100.0 * (W_S * n.sum(0) / w.s_cap + W_T * (cpu[:, None] * thr).sum(0) / w.t_cap)
        powered = st != OFF
        # ---- epoch boundary: measurements -> placement plan, fill-assist, count controller ----
        if t >= next_epoch:
            if acc_k:
                mean_thr = acc_thr / acc_k; var_thr = acc_thr2 / acc_k - mean_thr ** 2
                nn = np.maximum(acc_n / acc_k, 0.0); tot_n = nn.sum(1)
                m_hat = np.where(tot_n > 0.5, mean_thr.sum(1) / np.maximum(tot_n, 1e-9), m_hat)
                vv = np.where(nn > 0.5, np.maximum(var_thr, 0.0) / np.maximum(nn, 1e-9), 0.0)
                v_hat = np.where(tot_n > 0.5, (vv * nn).sum(1) / np.maximum(tot_n, 1e-9), v_hat)
                lm = acc_load / acc_k
                ls_m = acc_ls / acc_k; lmax_m = acc_lmax.copy()
                nL = int(w.site.max()) + 1                     # per-locality demand, all UPFs (PFCP usage)
                loc_s = np.bincount(w.site, weights=nn.sum(1), minlength=nL)
                loc_t = np.bincount(w.site, weights=np.maximum(mean_thr, 0.0).sum(1), minlength=nL)
                # per (visible class, site) epoch-mean load, session and throughput terms (PFCP usage reports)
                ls_cj = 100.0 * W_S * nn / w.s_cap[None, :]
                lt_cj = 100.0 * W_T * kq[:, None] * np.maximum(mean_thr, 0) / w.t_cap[None, :]
                nS = int(w.upf_site.max()) + 1
                vs_ls = np.zeros((V, nS)); vs_lt = np.zeros((V, nS))
                for s_ in range(nS):
                    cols = w.upf_site == s_
                    vs_ls[:, s_] = np.bincount(w.vis, weights=ls_cj[:, cols].sum(1), minlength=V)
                    vs_lt[:, s_] = np.bincount(w.vis, weights=lt_cj[:, cols].sum(1), minlength=V)
                arr_hist.append(arr_epoch.copy())
                cnt_ep = nn.sum(0)
                if rep:                                        # usage reports: per-class mean rate
                    tn = np.bincount(w.vis, weights=tot_n, minlength=V)
                    tt = np.bincount(w.vis, weights=np.maximum(mean_thr, 0.0).sum(1), minlength=V)
                    m_vis = np.where(tn > 0.5, tt / np.maximum(tn, 1e-9), m_vis)
                    # [IF:S4] every usage-derived aggregate reaches decision makers d_u after it was measured
                    #: per-type rates and variances, per-class rates, locality
                    # demand for the forecaster, class-by-site load terms for MPC-J. Report error applies to all.
                    usage_q.append((t, dict(m_hat=m_hat * noise(C), v_hat=v_hat * noise(C) ** 2,
                                            m_vis=m_vis * noise(V), loc_s=loc_s, loc_t=loc_t * noise(nL),
                                            vs_ls=vs_ls, vs_lt=vs_lt * noise(vs_lt.shape))))
            else:
                lm = load.copy(); cnt_ep = n.sum(0).astype(float)
            if rep:                                            # load reports, with error; per-session load per UPF
                lm = lm * noise(M)
                ps = np.where(cnt_ep >= 1.0, lm / np.maximum(cnt_ep, 1.0), np.nan)
                for s_ in range(int(w.upf_site.max()) + 1):
                    cols = w.upf_site == s_
                    if np.isfinite(ps[cols]).any():
                        ps[cols & ~np.isfinite(ps)] = np.nanmean(ps[cols])
                ps_rep = np.where(np.isfinite(ps), ps, np.nanmean(ps) if np.isfinite(ps).any() else 0.0)
            arr_hat = np.array(arr_hist[-3:]).mean(0) if arr_hist else np.array([n[s].sum() for s in sib]) * 0.0
            if rep:
                if not never_rep:                              # the cohort QU epochs old is now classified
                    ucur[0] = (ucur[0] + 1) % QU; ur[ucur[0]] = 0
                n_obs, _, _ = belief()
                while usage_q and usage_q[0][0] <= t - d_u + 1e-9:   # latest aggregates at least d_u old
                    usage_last[0] = usage_q.pop(0)
                us = usage_last[0]
                if us is not None:
                    t_obs = us[0]; u_ = us[1]
                    mh_obs, vh_obs = u_["m_hat"], u_["v_hat"]
                    unit_rep = unit_of(u_["m_vis"])
                    lc_obs = dict(t_obs=t_obs, loc_s=u_["loc_s"], loc_t=u_["loc_t"], vs_ls=u_["vs_ls"],
                                  vs_lt=u_["vs_lt"])
                else:                                          # nothing reported yet: priors only
                    mh_obs, vh_obs = w.m0.copy(), w.s0 ** 2
                    lc_obs = dict(t_obs=None, loc_s=None, loc_t=None, vs_ls=None, vs_lt=None)
            else:
                n_obs = n
                mh_obs, vh_obs = m_hat, v_hat
                lc_obs = dict(t_obs=t, loc_s=loc_s, loc_t=loc_t, vs_ls=vs_ls, vs_lt=vs_lt)
            # [IF:S5] epoch-mean measurements handed to planners and count controllers
            obs = Obs(t, n_obs.copy(), mh_obs * kq, vh_obs * kq ** 2, arr_hat, lm, np.zeros(M), accept.copy())
            if debug is not None:
                debug.append(dict(t=t, n=n.copy(), n_obs=n_obs.copy(), m_hat_raw=m_hat.copy(), m_hat_obs=mh_obs.copy(),
                                  v_hat_obs=np.array(vh_obs, float).copy(),
                                  unrep=unreported() if rep else np.zeros_like(n)))
            max_src_out = max(max_src_out, float(life.mu * epoch - src_left.min()))
            src_left[:] = life.mu * epoch; recv_left[:] = recv_cap
            glob_left[0] = np.inf if life.mu_global is None else life.mu_global * epoch
            planner.lifecycle = dict(t=t, t_obs=lc_obs["t_obs"], loc_s=lc_obs["loc_s"], loc_t=lc_obs["loc_t"])
            adv = planner.plan(obs, n_obs.copy())
            smf.apply(adv, arr_hat)
            n_new = n_obs + adv.migrate if (adv is not None and adv.migrate is not None) else n_obs.copy()
            n_new = np.maximum(n_new, 0)
            xcount[0] = 0
            req = int(np.maximum(n_obs - n_new, 0).sum())              # sessions the planner asked to move
            mv_types[:] = 0; mv_types_x[:] = 0; blind_mv[:] = [0, 0]
            mv = reconcile(n_obs, n_new)                               # [IF:I1] relocation request (routine)
            if debug is not None:
                debug[-1]["moved"] = mv_types.copy()                   # true types of this epoch's routine moves
                debug[-1]["moved_x"] = mv_types_x.copy()               # ... of its cross-site ones
            if meas_on:
                mig["routine"] += mv; mig_x["routine"] += xcount[0]; mig_req[0] += req
                blind_acc[0] += blind_mv[0]; blind_acc[1] += blind_mv[1]
            # [IF:I3a] fill-assist: bring newly serving UPFs up to the site's mean LOAD. Donors are the peers above the mean
            # load, in proportion to their excess; each donor gives sessions in its own class mix, as many as carry its
            # share at its mean load per session. (Until 2026-11-09 this balanced session COUNTS, which left a UPF
            # holding fewer but heavier sessions untouched: it then overloaded when activity rose, e.g. in the rush.)
            n = counts()
            ul = 100.0 * (W_S / w.s_cap[None, :] + W_T * (m_eff * kq)[:, None] / w.t_cap[None, :])   # expected, per session
            for j in (np.where(filling & accept)[0] if life.fill_rule == "count" else []):
                # naive rule (before 2026-11-09): fill to the site's mean session COUNT, from peers above it
                peers = np.where((w.upf_site == w.upf_site[j]) & accept)[0]
                goal = n[:, peers].sum() / len(peers)
                need = int(goal - n[:, j].sum())
                if need <= 0:
                    filling[j] = False; continue
                budget = int(min(need, life.mu * epoch))
                srcs = [p for p in peers if p != j]
                excess = np.maximum(n[:, srcs].sum(0) - goal, 0.0)
                if excess.sum() <= 0:
                    filling[j] = False; continue
                for p, q in zip(srcs, np.floor(budget * excess / excess.sum()).astype(int)):
                    fill_from(p, j, int(q), mh_obs)
                n = counts()
            for j in (np.where(filling & accept)[0] if (rep and life.fill_rule == "load") else []):
                # report mode: loads from reports (per-session x exact count); donor sessions drawn at random
                peers = np.where((w.upf_site == w.upf_site[j]) & accept)[0]
                Lall = est_load(n); Lp = Lall[peers]; goal = Lp.sum() / len(peers)
                need = goal - Lall[j]
                if need <= FILL_TOL:
                    filling[j] = False; continue
                srcs = peers[peers != j]; Ls = Lall[srcs]
                excess = np.maximum(Ls - goal, 0.0)
                if excess.sum() <= 0:
                    filling[j] = False; continue
                sess = need * excess / excess.sum() / np.maximum(ps_rep[srcs], 1e-12)
                budget = life.mu * epoch
                if sess.sum() > budget:
                    sess *= budget / sess.sum()
                for p, q, lp in zip(srcs, np.floor(sess).astype(int), sess * ps_rep[srcs]):
                    fill_from(p, j, int(q), mh_obs, load_cap=lp if life.fill_pick in ("heavy", "light") else None)
                n = counts()
            for j in (np.where(filling & accept)[0] if (not rep and life.fill_rule == "load") else []):
                peers = np.where((w.upf_site == w.upf_site[j]) & accept)[0]
                Lp = (ul[:, peers] * n[:, peers]).sum(0); goal = Lp.sum() / len(peers)
                need = goal - Lp[peers == j][0]
                if need <= FILL_TOL:
                    filling[j] = False; continue
                srcs = [p for p in peers if p != j]
                Ls = Lp[peers != j]; ns = n[:, srcs].sum(0).astype(float)
                excess = np.maximum(Ls - goal, 0.0)
                if excess.sum() <= 0:
                    filling[j] = False; continue
                sess = need * excess / excess.sum() / np.maximum(Ls / np.maximum(ns, 1.0), 1e-12)
                budget = life.mu * epoch                           # sources' shared budgets cap it further
                if sess.sum() > budget:
                    sess *= budget / sess.sum()
                alloc = np.floor(sess).astype(int)
                for p, q, lp in zip(srcs, alloc, sess * Ls / np.maximum(ns, 1.0)):
                    fill_from(p, j, int(q), mh_obs, load_cap=lp if life.fill_pick in ("heavy", "light") else None)
                n = counts()
            # [IF:S6] count controller: desired SERVING count per site (scale-out / scale-in requests)
            controller.lifecycle = dict(st=st, t_ready=t_ready, t=t, epoch=epoch, ls=ls_m, lmax=lmax_m,
                                        n_upf=counts().sum(0), life=life,   # what the planner observes
                                        **lc_obs)   # usage aggregates as delivered (delayed in report mode)
            carrying = (st == SERVE) | (st == DRAIN) | (st == EVAC)       # demand is measured where it sits
            want = controller.decide(t, lm, carrying, w)
            if adviser is not None:
                smf.apply(adviser.advisory(), arr_hat)
            tgt = getattr(controller, "target", None) or getattr(controller, "base_target", None) or life.target
            for s_, d in want.items():
                slots = np.where(w.upf_site == s_)[0]
                usable = slots[: int(w.site_slots[s_])] if w.site_slots is not None else slots
                serving = [j for j in slots if st[j] == SERVE]
                booting = [j for j in slots if st[j] == BOOT]
                closing = [j for j in slots if st[j] in (DRAIN, EVAC)]
                if d > len(serving) + len(booting):
                    need = d - len(serving) - len(booting)
                    for j in sorted(closing, key=lambda j: -n[:, j].sum())[:need]:   # reuse: no spin-up
                        st[j] = SERVE; need -= 1
                        if meas_on:
                            ev["reuse"] += 1
                    for j in [j for j in usable if st[j] == OFF][:need]:
                        st[j] = BOOT; t_ready[j] = t + spinup
                        if meas_on:
                            ev["scale_out"] += 1
                elif d < len(serving) and not booting and len(serving) > 1:
                    # victim: fewest sessions among UPFs whose load fits in the rest of the site's headroom
                    # below the controller's target (water-filling then keeps every receiver <= target);
                    # if none fits, the scale-in is refused this epoch (formulation section 6, step 1)
                    jv = None
                    for j in sorted(serving, key=lambda j: n[:, j].sum()):
                        rest = [r for r in serving if r != j]
                        if lm[j] <= np.maximum(tgt - lm[rest], 0.0).sum():
                            jv = j; break
                    if jv is None:
                        n_refused += int(meas_on)               # [IF:I3c] scale-in refused
                    else:
                        st[jv] = DRAIN; t_close[jv] = t; filling[jv] = False   # [IF:S7] closed to arrivals
            accept = st == SERVE; powered = st != OFF
            acc_thr[:] = 0; acc_thr2[:] = 0; acc_n[:] = 0; acc_k = 0; acc_load[:] = 0; acc_ls[:] = 0; acc_lmax[:] = 0
            arr_epoch[:] = 0
            next_epoch = t + epoch
            n = counts(); thr, m_eff = throughput(n)
            load = 100.0 * (W_S * n.sum(0) / w.s_cap + W_T * (cpu[:, None] * thr).sum(0) / w.t_cap)
        # ---- SMF views (PFCP load snapshot + own placements), arrivals ---- [IF:S3] load reports
        if tau <= 0 or t - snap_t >= tau:
            load_t = load                                      # true load; the report adds error in report mode
            load = load * noise(M) if rep else load
            vt = smf.cfg.view_tau_s if smf.cfg.view != "raw" else 0.0   # EWMA time constant of the view;
            ls_v = 100.0 * W_S * n.sum(0) / w.s_cap           # the session term is known exactly (SMF placed them)
            if smf.cfg.view == "rate":
                # smooth the per-session throughput term and multiply by the exact session count, so the
                # deterministic growth of a filling UPF is not lagged (only the burst noise is smoothed)
                cnt_v = n.sum(0).astype(float)
                r_now = np.where(cnt_v > 0, (load - ls_v) / np.maximum(cnt_v, 1.0), np.nan)
                if vt > 0 and snap_t > -1e17:
                    a_v = np.exp(-(t - snap_t) / vt)
                    keep = (st == SERVE) & np.isfinite(snap_r) & np.isfinite(r_now)
                    snap_r = np.where(keep, a_v * snap_r + (1 - a_v) * r_now, np.where(np.isfinite(r_now), r_now, snap_r))
                else:
                    snap_r = np.where(np.isfinite(r_now), r_now, snap_r)
                snap_thr = np.where(cnt_v > 0, np.nan_to_num(snap_r) * cnt_v, 0.0)
            elif vt > 0 and snap_t > -1e17:
                a_v = np.exp(-(t - snap_t) / vt)
                snap_thr = np.where(st == SERVE, a_v * snap_thr + (1 - a_v) * (load - ls_v), load - ls_v)
            else:
                snap_thr = load - ls_v
            snap_load = ls_v + snap_thr
            snap_cnt = n.sum(0).astype(float); snap_t = t
            for o in own:
                o[:] = 0
            load = load_t
        unit_load = unit_rep if rep else 100.0 * (W_S / w.s_cap[None, :] + W_T * (m_eff * kq)[:, None] / w.t_cap[None, :])
        view_fn = lambda k: (snap_load + (unit_load * own[k]).sum(0), snap_cnt + own[k].sum(0))
        A_vhb = plant.arrival_draw(t)                           # (V, KH, B)
        A_cb = A_vhb.reshape(V * KH, B)
        arr_epoch += A_vhb.sum((1, 2))
        blocked += place(A_cb, view_fn, accept, uload=unit_load)
        n = counts(); thr, m_eff = throughput(n)
        load = 100.0 * (W_S * n.sum(0) / w.s_cap + W_T * (cpu[:, None] * thr).sum(0) / w.t_cap)
        acc_thr += thr; acc_thr2 += thr ** 2; acc_n += n; acc_k += 1; acc_load += load
        acc_ls += 100.0 * W_S * n.sum(0) / w.s_cap; acc_lmax = np.maximum(acc_lmax, load)
        if meas_on and record is not None:
            lc_ = 100.0 * (W_S * n / w.s_cap[None, :] + W_T * cpu[:, None] * thr / w.t_cap[None, :]).sum(1)
            record.append(np.bincount(w.vis, weights=lc_, minlength=V))
        if meas_on:
            rel_ = (st == OFF) & (t - t_off < life.release_s)
            inst_s += w.dt * (int(powered.sum()) + int(rel_.sum()))
            cap_s += w.dt * (float(capw[powered].sum()) + float(capw[rel_].sum()))   # energy if power ~ capacity
            on = (st == SERVE) | (st == DRAIN) | (st == EVAC)
            lo = load[on]
            worst.append(float(lo.max()))
            over100 += int((lo > 100).sum()); above60 += int((lo > 60).sum()); nmeas += int(on.sum())
            satj = ((cpu[:, None] * thr).sum(0) > w.t_cap) & on   # throughput term above capacity (UpfOI may be < 100)
            ev["sat_pairs"] += int(satj.sum()); ev["sat_steps"] += int(satj.any())
            if trace is not None:
                trace.append((t, float(lo.max()), np.bincount(w.upf_site[st == SERVE], minlength=int(w.upf_site.max()) + 1)))
            if trace_detail is not None and (t + 1e-9) % epoch < w.dt:
                ls_ = 100.0 * W_S * n.sum(0) / w.s_cap
                lm_ = 100.0 * W_T * (cpu[:, None] * n * m_eff[:, None]).sum(0) / w.t_cap
                hv_ = np.array([sib[v][-1] for v in range(V)])
                trace_detail.append(dict(t=float(t), st=st.copy(), n=n.sum(0).copy(), n_heavy=n[hv_].sum(0).copy(),
                                         l_sess=ls_, l_mean=lm_, l_burst=load - ls_ - lm_))
            crit = n[w.critical].sum(0).astype(float)
            crit_time += crit[on].sum(); crit_bad += crit[on][lo > qos_thr].sum()
            sess_acc += n.sum(); nsess += 1
            # within-site imbalance among SERVING UPFs: (max - mean), split into session and throughput terms
            ls_ = 100.0 * W_S * n.sum(0) / w.s_cap; lt_ = load - ls_
            for s_ in range(int(w.upf_site.max()) + 1):
                js_ = np.where((w.upf_site == s_) & (st == SERVE))[0]
                if len(js_) > 1:
                    imb_acc[0] += load[js_].max() - load[js_].mean()
                    imb_acc[1] += ls_[js_].max() - ls_[js_].mean()
                    imb_acc[2] += lt_[js_].max() - lt_[js_].mean()
                    imb_acc[3] += 1
    if life.fill_release:                                      # released, not migrated: report as session breaks
        mig["fill_rel"] = mig.pop("fill"); mig_x.pop("fill", None)
    out = Out4(policy.name, getattr(controller, "name", "?"), np.array(worst), over100 / max(1, nmeas),
               float(np.mean(np.array(worst) > 60)), above60 / max(1, nmeas), crit_bad / max(crit_time, 1e-9), blocked / max(1, requests),
               inst_s / 3600.0, mig, sess_acc / max(nsess, 1), drain_s, _time.perf_counter() - t0w, mig_x)
    out._days = (w.duration - w.warmup) / 86400.0
    out.n_refused = n_refused; out.max_src_out = max_src_out; out.cap_h = cap_s / 3600.0
    out.routine_requested = mig_req[0]
    out.routine_blind = list(blind_acc)                        # [all, cross-site]
    out.solver = dict(solvelog.STATS)                          # optimizer solves and fallbacks
    out.events = dict(ev, steps=len(worst), pairs=nmeas)
    k_ = max(imb_acc[3], 1)
    out.imb = dict(load=imb_acc[0] / k_, sess=imb_acc[1] / k_, thr=imb_acc[2] / k_)
    return out
