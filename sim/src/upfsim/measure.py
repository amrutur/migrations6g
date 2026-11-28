"""Measurement: the Recorder (per-step measurements) and Result (a run's result)."""
from __future__ import annotations

import time as _time
from dataclasses import dataclass

import numpy as np

from . import solvelog
from .constants import DRAIN, EVAC, OFF, SERVE
from .context import Part


@dataclass
class Result:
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
        per_day = np.array_split(self.worst, max(int(round(days)), 1))     # the worst UPF, day by day of the window
        return dict(policy=self.policy, ctrl=self.ctrl, p99=float(np.percentile(self.worst, 99)),
                    peak=float(self.worst.max()), over100=self.over100, over60=self.over60, above60=self.above60,
                    qos_viol=self.qos_viol, blocked=self.blocked, inst_h=self.inst_h,
                    by_day=[dict(p99=float(np.percentile(x, 99)), peak=float(x.max())) for x in per_day if len(x)],
                    served=getattr(self, 'served', None), unserved_over=getattr(self, 'unserved_over', None),
                    cap_h=getattr(self, 'cap_h', None),     # capacity-weighted instance-hours (= inst_h if uniform)
                    routine_requested=getattr(self, 'routine_requested', None),   # vs mig_total["routine"]: clipping
                    routine_blind=getattr(self, 'routine_blind', None),  # routine moves of unreported sessions [all, cross]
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
                    mig_x_total=self.mig_x, mig_cost=getattr(self, 'mig_cost', None),
                    mig_x_per_sess_day={k: v / max(self.sess_mean, 1.0) / days for k, v in (self.mig_x or {}).items()})


class Recorder(Part):
    """The measurements of a run and its result row."""
    uses = ('plant', 'pool', 'migration', 'lifecycle', 'placer')

    def setup(self):
        w = self.ctx.w
        self.ev = dict(scale_out=0, reuse=0, drain_departures=0, sat_steps=0, sat_pairs=0)  # instrumentation (measured span)
        self.worst = []; self.over100 = 0; self.above60 = 0; self.nmeas = 0; self.crit_time = 0.0; self.crit_bad = 0.0
        self.blocked = 0; self.over_s = 0.0                       # session-steps beyond capacity (UpfOI > 100)
        self.inst_s = 0.0; self.sess_acc = 0.0; self.nsess = 0
        self.capw = w.t_cap / w.t_cap.min()  # capacity weight: 1 = a standard UPF (mixed fleet: 2)
        self.cap_s = 0.0                                           # capacity-weighted powered instance-seconds
        self.imb_acc = np.zeros(4)                                 # load gap, session-term gap, thr-term gap, count

    def result(self) -> Result:
        cx = self.ctx
        if cx.life.fill_release:                                      # released, not migrated: report as session breaks
            self.migration.mig["fill_rel"] = self.migration.mig.pop("fill"); self.migration.mig_x.pop("fill", None)
        out = Result(cx.policy.name, getattr(cx.controller, "name", "?"), np.array(self.worst), self.over100 / max(1, self.nmeas),
                   float(np.mean(np.array(self.worst) > 60)), self.above60 / max(1, self.nmeas),
                   self.crit_bad / max(self.crit_time, 1e-9), self.blocked / max(1, self.placer.requests),
                   self.inst_s / 3600.0, self.migration.mig, self.sess_acc / max(self.nsess, 1), self.lifecycle.drain_s,
                   _time.perf_counter() - self.t0w, self.migration.mig_x)
        out._days = (cx.w.duration - cx.w.warmup) / 86400.0
        # served demand: session-time not beyond capacity. On a UPF above 100 the share (load - 100) / load of its
        # session-time is unserved; a blocked session is unserved for a mean lifetime (it is in neither count).
        dw = cx.w.spec.dwell; life_steps = float(dw.q @ dw.H) / cx.w.dt
        lost = self.over_s + self.blocked * life_steps
        out.unserved_over = self.over_s / max(self.sess_acc, 1.0)
        out.served = 1.0 - lost / max(self.sess_acc + self.blocked * life_steps, 1.0)
        out.n_refused = self.lifecycle.n_refused; out.max_src_out = self.migration.max_src_out; out.cap_h = self.cap_s / 3600.0
        out.routine_requested = self.migration.mig_req[0]
        out.routine_blind = list(self.migration.blind_acc)  # [all, cross-site]
        out.mig_cost = self.migration.cost                 # cost of all moves (topology.migration), measured window
        out.solver = dict(solvelog.STATS)                          # optimizer solves and fallbacks
        out.events = dict(self.ev, steps=len(self.worst), pairs=self.nmeas)
        k_ = max(self.imb_acc[3], 1)
        out.imb = dict(load=self.imb_acc[0] / k_, sess=self.imb_acc[1] / k_, thr=self.imb_acc[2] / k_)
        return out

    def measure(self):
        """Measure the step (after the warm-up): powered instances, the worst UPF, QoS exposure, imbalance."""
        cx = self.ctx
        if self.clock.meas_on and cx.record is not None:
            lc_ = 100.0 * (cx.W_S * self.plant.n / cx.w.s_cap[None, :] + cx.W_T * cx.cpu[:, None] * self.plant.thr / cx.w.t_cap[None, :]).sum(1)
            cx.record.append(np.bincount(cx.w.bundle, weights=lc_, minlength=cx.V))
        if self.clock.meas_on:
            rel_ = (self.pool.st == OFF) & (self.clock.t - self.pool.t_off < cx.life.release_s)
            self.inst_s += cx.w.dt * (int(self.pool.powered.sum()) + int(rel_.sum()))
            self.cap_s += cx.w.dt * (float(self.capw[self.pool.powered].sum()) + float(self.capw[rel_].sum()))  # energy if power ~ capacity
            on = (self.pool.st == SERVE) | (self.pool.st == DRAIN) | (self.pool.st == EVAC)
            lo = self.plant.load[on]
            self.worst.append(float(lo.max()))
            self.over100 += int((lo > 100).sum()); self.above60 += int((lo > 60).sum()); self.nmeas += int(on.sum())
            satj = ((cx.cpu[:, None] * self.plant.thr).sum(0) > cx.w.t_cap) & on  # throughput term above capacity (UpfOI may be < 100)
            self.ev["sat_pairs"] += int(satj.sum()); self.ev["sat_steps"] += int(satj.any())
            if cx.trace is not None:
                cx.trace.append((self.clock.t, float(lo.max()),
                                 np.bincount(cx.w.upf_site[self.pool.st == SERVE], minlength=int(cx.w.upf_site.max()) + 1)))
            if cx.trace_detail is not None and (self.clock.t + 1e-9) % cx.epoch < cx.w.dt:
                ls_ = 100.0 * cx.W_S * self.plant.n.sum(0) / cx.w.s_cap
                lm_ = 100.0 * cx.W_T * (cx.cpu[:, None] * self.plant.n * self.plant.m_eff[:, None]).sum(0) / cx.w.t_cap
                hv_ = np.array([cx.sib[v][-1] for v in range(cx.V)])
                cx.trace_detail.append(dict(t=float(self.clock.t), st=self.pool.st.copy(), n=self.plant.n.sum(0).copy(),
                                            n_heavy=self.plant.n[hv_].sum(0).copy(),
                                         l_sess=ls_, l_mean=lm_, l_burst=self.plant.load - ls_ - lm_))
            nj = self.plant.n.sum(0)[on].astype(float); hot = lo > 100.0
            self.over_s += float((nj[hot] * (lo[hot] - 100.0) / lo[hot]).sum())
            crit = self.plant.n[cx.w.critical].sum(0).astype(float)
            self.crit_time += crit[on].sum(); self.crit_bad += crit[on][lo > cx.qos_thr].sum()
            self.sess_acc += self.plant.n.sum(); self.nsess += 1
            # within-site imbalance among SERVING UPFs: (max - mean), split into session and throughput terms
            ls_ = 100.0 * cx.W_S * self.plant.n.sum(0) / cx.w.s_cap; lt_ = self.plant.load - ls_
            for s_ in range(int(cx.w.upf_site.max()) + 1):
                js_ = np.where((cx.w.upf_site == s_) & (self.pool.st == SERVE))[0]
                if len(js_) > 1:
                    self.imb_acc[0] += self.plant.load[js_].max() - self.plant.load[js_].mean()
                    self.imb_acc[1] += ls_[js_].max() - ls_[js_].mean()
                    self.imb_acc[2] += lt_[js_].max() - lt_[js_].mean()
                    self.imb_acc[3] += 1
