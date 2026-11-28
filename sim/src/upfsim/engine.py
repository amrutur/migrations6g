"""The simulation: one run of a Scenario under a placement policy and a count controller.

`Simulation` builds the parts and runs the steps; the state and the operations on it are in the parts:

    context.py     Context (what no part changes), Clock, Part
    plant.py       Plant: sessions per hidden class, lifetime branch and UPF; survival; traffic; load
    lifecycle.py   Life (parameters), UPFPool, Lifecycle: boot, fill, drain, evacuate, apply the count decision
    migration.py   MigrationExecutor: every move of a session, its rate limits and counts
    reports.py     Reports: what SMFs, planners and count controllers are shown
    placer.py      Placer: arrivals through the SMF rule
    measure.py     Recorder, Result: measurements and the result

Model: the paper's System Model (lifecycle procedure) and docs/workload_model.md (traffic).
Powered instances (booting, serving, draining) are charged as instance-hours; migrations are counted by path
(routine, fill-assist, evacuation, forced).
"""
from __future__ import annotations

import time as _time

import numpy as np

from . import solvelog
from .constants import DRAIN, EVAC, OFF, SERVE
from .context import Clock, Context
from .lifecycle import Life, Lifecycle, UPFPool
from .measure import Result, Recorder
from .decisions import MoveReport, delta_from_moves, is_pinned
from .obs import CountObs
from .migration import MigrationExecutor
from .placement import Placement
from .placer import Placer
from .plant import Plant
from .reports import Reports
from .world import Scenario

FILL_TOL = 0.5                   # fill-assist stops when the new UPF is within this many UpfOI points of the mean


class Simulation:
    """One run: a Scenario, a placement policy and a count controller, stepped at w.dt (see simulate).

    The state and the operations on it live in the parts; this class builds and links them, and runs the steps:
        plant       sessions per hidden class, branch and UPF; survival; load
        pool        each UPF's lifecycle state
        migration   every move of a session: rate limits, draws, counts
        lifecycle   fill a new UPF, drain and evacuate a closing one, apply the count decision
        reports     what SMFs, planners and count controllers are shown
        placer      arrivals, placed by the SMF rule
        rec         measurements and the result"""

    def __init__(self, w: Scenario, policy: Placement, controller, *, life: Life = Life(), K=1, tau=0.0, epoch=60.0, seed=0,
                 qos_thr=85.0, max_chunks=400, spinup=120.0, record=None,
                 obs_mode="oracle", d_u=0.0, obs_err=0.0, debug=None, trace=None, trace_detail=None, source=None):
        t0w = _time.perf_counter()
        solvelog.reset()
        self.ctx = Context(w, policy, controller, life=life, K=K, tau=tau, epoch=epoch, seed=seed, qos_thr=qos_thr,
                           max_chunks=max_chunks, spinup=spinup, record=record, obs_mode=obs_mode, d_u=d_u,
                           obs_err=obs_err, debug=debug, trace=trace, trace_detail=trace_detail)
        self.clock = Clock()
        self.plant, self.pool, self.migration, self.lifecycle = Plant(), UPFPool(), MigrationExecutor(), Lifecycle()
        self.reports, self.placer, self.rec = Reports(), Placer(), Recorder()
        parts = dict(plant=self.plant, pool=self.pool, migration=self.migration, lifecycle=self.lifecycle,
                     reports=self.reports, placer=self.placer, rec=self.rec)
        for part in parts.values():
            part.link(self.ctx, self.clock, parts)
        self.rec.t0w = t0w
        self.plant.setup(seed, source)
        if life.start == "home":                                   # one start state per seed (upfsim.start)
            from .start import home_first
            c = self.ctx; n0 = np.zeros((c.C, c.B), np.int64); init = self.plant.source.initial()
            for v in range(c.V):
                n0[c.sib[v]] = init[v]
            c.start = home_first(w, n0, self.plant.source.activity0(), life.start_level)
        self.pool.setup(); self.migration.setup(); self.lifecycle.setup()
        self.reports.setup(); self.placer.setup(); self.rec.setup()
        self.placer.place_initial()
        self.steps = int(w.duration / w.dt)

    def run(self) -> Result:
        """Step the run and return its result. The order within a step is part of the model."""
        c, clock = self.ctx, self.clock
        for step in range(self.steps):
            clock.t = step * c.w.dt
            clock.meas_on = clock.t >= c.w.warmup
            self.lifecycle.transitions()  # booted UPFs serve; drained UPFs are evacuated, empty ones power off
            self.plant.survive()                       # sessions end
            self.plant.advance_traffic()               # activity and burst noise
            self.plant.refresh()
            self.pool.powered = self.pool.st != OFF
            if clock.t >= clock.next_epoch:
                self._epoch_boundary()  # reports, placement plan, routine moves, fill-assist, count decision
            self.reports.refresh_views()               # load reports to the SMFs [IF:S3]
            self.placer.arrivals()                     # arrivals, placed by the SMF rule
            self.plant.refresh()
            self.reports.accumulate()
            self.rec.measure()
        return self.rec.result()

    def _epoch_boundary(self):
        """Every control epoch: measurements -> placement plan -> fill-assist -> count controller."""
        obs, n_obs, mh_obs, lc_obs, lm, arr_hat = self.reports.close_epoch()
        self.migration.new_epoch()
        self._placement_plan(obs, n_obs, lc_obs, arr_hat)
        self.lifecycle.fill_assist(mh_obs)
        want = self._count_decision(lm, lc_obs, arr_hat)
        self.lifecycle.apply_counts(want, lm)
        self.reports.reset_epoch()
        self.clock.next_epoch = self.clock.t + self.ctx.epoch
        self.plant.refresh()

    def _placement_plan(self, obs, n_obs, lc_obs, arr_hat):
        """The placement planner advises (shares for the SMFs, moves); its routine moves are executed."""
        cx = self.ctx
        obs.usage = dict(t=self.clock.t, **lc_obs)                 # usage aggregates as delivered
        obs.moves_report = self.migration.report                   # what the previous epoch's moves did
        dec = cx.planner.plan(obs, n_obs.copy())
        adv = dec.placement if dec is not None else None
        cx.smf.apply(adv, arr_hat)                                 # weights and bias [IF:S2]
        moves = adv.moves if (adv is not None and adv.moves) else []
        pinned = [m for m in moves if is_pinned(m)]                # UPFs and heaviness given: the change of counts
        native = [m for m in moves if not is_pinned(m)]            # bundle level: the executor picks
        n_new = n_obs + delta_from_moves(pinned, cx.w) if pinned else n_obs.copy()
        n_new = np.maximum(n_new, 0)
        self.migration.xcount[0] = 0
        req = int(np.maximum(n_obs - n_new, 0).sum())              # sessions the planner asked to move
        self.migration.mv_types[:] = 0; self.migration.mv_types_x[:] = 0; self.migration.blind_mv[:] = [0, 0]
        mv = self.migration.reconcile(n_obs, n_new)                               # [IF:I1] relocation request (routine)
        if cx.debug is not None:
            cx.debug[-1]["moved"] = self.migration.mv_types.copy()  # true types of this epoch's routine moves
            cx.debug[-1]["moved_x"] = self.migration.mv_types_x.copy()               # ... of its cross-site ones
        if self.clock.meas_on:
            self.migration.mig["routine"] += mv; self.migration.mig_x["routine"] += self.migration.xcount[0]; self.migration.mig_req[0] += req
            self.migration.blind_acc[0] += self.migration.blind_mv[0]; self.migration.blind_acc[1] += self.migration.blind_mv[1]
        x_pinned = self.migration.xcount[0]
        nm = nx = na = 0
        if native:                                                 # [IF:I1] relocation requests, bundle level
            nm, nx, na = self.migration.execute_moves(native)
            if self.clock.meas_on:
                self.migration.mig["routine"] += nm; self.migration.mig_x["routine"] += nx; self.migration.mig_req[0] += na
        self.migration.report = MoveReport(requested=req + na, executed=mv + nm, cross_site=x_pinned + nx)

    def _count_decision(self, lm, lc_obs, arr_hat):
        """The count controller decides the serving UPFs wanted per site."""
        cx = self.ctx
        # [IF:S6] count controller: desired SERVING count per site (scale-out / scale-in requests)
        st = self.pool.st
        cobs = CountObs(t=self.clock.t, epoch=cx.epoch, load=lm,
                        carrying=(st == SERVE) | (st == DRAIN) | (st == EVAC),   # demand is measured where it sits
                        state=st, t_ready=self.pool.t_ready, load_session=self.reports.ls_m,
                        load_max=self.reports.lmax_m, sessions=self.plant.counts().sum(0), life=cx.life,
                        usage=dict(t=self.clock.t, **lc_obs))      # usage aggregates as delivered (late in report mode)
        dec = cx.controller.decide(cobs, cx.w)
        if dec.placement is not None:                              # a controller that also advises placement
            cx.smf.apply(dec.placement, arr_hat)
        return dec.counts.serving


def simulate(w: Scenario, policy: Placement, controller, *, life: Life = Life(), K=1, tau=0.0, epoch=60.0, seed=0,
              qos_thr=85.0, max_chunks=400, spinup=120.0, record=None,
              obs_mode="oracle", d_u=0.0, obs_err=0.0, debug=None, trace=None, trace_detail=None, source=None) -> Result:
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
    return Simulation(w, policy, controller, life=life, K=K, tau=tau, epoch=epoch, seed=seed,
                      qos_thr=qos_thr, max_chunks=max_chunks, spinup=spinup, record=record, obs_mode=obs_mode, d_u=d_u,
                      obs_err=obs_err, debug=debug, trace=trace, trace_detail=trace_detail, source=source).run()
