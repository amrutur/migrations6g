"""What the parts of a run share: the Context (nothing in it changes during a run), the Clock, and the Part base."""
from __future__ import annotations

import numpy as np

from .smf import SMF
from .streams import stream


class Context:
    """What every part of a run shares and none changes: the scenario, the lifecycle parameters, the information
    mode, sizes, the random streams, and the decision makers (SMF, planner, count controller)."""

    def __init__(self, w, policy, controller, *, life, K, tau, epoch, seed, qos_thr, max_chunks, spinup, record,
                 obs_mode, d_u, obs_err, debug, trace, trace_detail):
        if obs_mode not in ("oracle", "report"):
            raise ValueError(obs_mode)
        self.w, self.policy, self.controller, self.life = w, policy, controller, life
        self.K, self.tau, self.epoch, self.spinup, self.seed = K, tau, epoch, spinup, seed
        self.qos_thr, self.max_chunks = qos_thr, max_chunks
        self.record, self.debug, self.trace, self.trace_detail = record, debug, trace, trace_detail
        self.d_u, self.obs_err = d_u, obs_err
        self.W_S, self.W_T = w.w_s, w.w_t                          # UpfOI weights of this world (config: upfoi)
        cpu = getattr(w, "cpu_int", None)                          # (C,) CPU per unit throughput (packet-size mix)
        self.cpu = np.ones(w.C) if cpu is None else np.asarray(cpu, float)
        self.FILL_TOL = life.fill_tol
        self.C, self.M, self.V = w.C, w.M, w.V
        self.KH = len(w.spec.heaviness.p); self.B = len(w.spec.dwell.q)
        self.sib = [np.where(w.bundle == v)[0] for v in range(self.V)]      # hidden classes of each visible class
        self.rep = obs_mode == "report"
        self.kq = np.ones(self.C) if self.rep else self.cpu          # intensity a planner uses: profiled average (report)
        self.prior = np.zeros(self.C)                              # heaviness-type share within its visible class
        for v in range(self.V):
            self.prior[self.sib[v]] = w.spec.heaviness.p
        # [IF:S4] report mode: which sessions have been classified by a usage report. Sessions
        # arrive unreported, in a cohort per epoch (a ring of QU slots); at each epoch boundary the cohort that is QU
        # epochs old becomes reported (every member at least d_u old). d_u = 0: everything is reported at the boundary
        # before planners act. d_u >= the run: nothing is ever reported. A moved session keeps its status; a session
        # set up again (release, forced re-establishment) or whose heaviness changes is a new, unreported one.
        self.never_rep = self.rep and d_u >= w.duration
        self.QU = (1 if self.never_rep else int(np.ceil(d_u / epoch - 1e-9)) + 1) if self.rep else 0
        # random streams (upfsim.streams); the traffic's own are the source's and the plant's burst noise
        self.rs = stream(seed, "plant.survival")
        self.rr = stream(seed, "plant.heaviness")
        self.rh = stream(seed, "placement")
        self.rm = stream(seed, "migration")
        self.ro = stream(seed, "reports.error")
        # placement = SMF configuration + advisory planner (upfsim.smf); a count controller may also advise (MPC-J)
        self.smf = SMF(policy.smf); self.smf.reset(w, stream(seed, "smf"), K)
        self.planner = policy.planner; self.planner.reset(w, stream(seed, "planner"), K)
        if hasattr(controller, "reset") and controller is not self.planner:   # a controller with state of its own;
            controller.reset(w, stream(seed, "controller"), K)                # one object in both roles is reset once
        self.smf.apply(self.planner.initial_advice())
        self.start = None                                          # (g, Q) of upfsim.start.home_first, set by the run
        if life.start not in ("policy", "home"):
            raise ValueError(f"lifecycle.start: {life.start!r}")


class Clock:
    """The run's time: t (s), whether the measured window has begun, and the next epoch boundary."""

    def __init__(self):
        self.t, self.meas_on, self.next_epoch = 0.0, False, 0.0


class Part:
    """A part of the simulation. Each part names the other parts it uses (`uses`); `link` gives it the shared
    context, the clock and exactly those parts, as attributes."""
    uses: tuple = ()

    def link(self, ctx, clock, parts):
        self.ctx, self.clock = ctx, clock
        for name in self.uses:
            setattr(self, name, parts[name])
