"""Reports: what the SMFs, the planners and the count controllers are shown, with delays and errors."""
from __future__ import annotations

import numpy as np

from .constants import SERVE
from .context import Part
from .obs import Obs


class Reports(Part):
    """What decision makers see: load reports to the SMFs, usage reports and epoch means to planners and count
    controllers, with their delays and errors."""
    uses = ('plant', 'pool', 'placer')

    def setup(self):
        c = self.ctx; w = c.w; C, M, V = c.C, c.M, c.V
        self.acc_thr = np.zeros((C, M)); self.acc_thr2 = np.zeros((C, M)); self.acc_n = np.zeros((C, M)); self.acc_k = 0
        self.acc_load = np.zeros(M); self.arr_hist = []; self.arr_epoch = np.zeros(V)
        self.acc_ls = np.zeros(M); self.acc_lmax = np.zeros(M); self.ls_m = np.zeros(M); self.lmax_m = np.zeros(M)
        self.m_hat = w.m0.copy(); self.v_hat = w.s0 ** 2
        self.snap_load = np.zeros(M); self.snap_cnt = np.zeros(M); self.snap_t = -1e18; self.snap_thr = np.zeros(M)
        self.snap_r = np.full(M, np.nan)  # smoothed per-session throughput term (view_mode 'rate')
        self.loc_s = self.loc_t = None; self.vs_ls = self.vs_lt = None
        self.m_vis = np.array([(c.prior[s] * w.m0[s]).sum() for s in c.sib])  # reported per-session rate per visible class
        self.unit_rep = self.plant.unit_of(self.m_vis)
        self.ps_rep = None                                         # (M,) reported per-session load, last epoch
        self.usage_q = []                                          # (t, usage-derived aggregates), delivered after d_u
        self.usage_last = [None]                                   # the latest delivered entry

    def noise(self, shape):
        cx = self.ctx
        return np.exp(cx.obs_err * cx.ro.standard_normal(shape) - 0.5 * cx.obs_err ** 2) if cx.obs_err > 0 else 1.0

    def est_load(self, n):
        """Report mode: per-UPF load as the network sees it -- reported per-session load x exact session count."""
        return n.sum(0) * self.ps_rep

    def belief(self):                                              # [IF:S4] usage reports, delayed d_u
        """Report mode: what a planner is shown. Returns (n_obs, R, U): n_obs (C, M) = reported sessions by their
        reported type R, plus each visible class's unreported sessions spread over its types at the prior mix
        (largest remainder); U (C, M) is the true type split of the unreported ones (never shown to a planner)."""
        cx = self.ctx
        U = self.plant.unreported(); R = self.plant.counts() - U
        out = R.copy()
        for v in range(cx.V):
            cs = cx.sib[v]; tot = U[cs].sum(0)
            if not tot.any():
                continue
            exp_ = tot[None, :] * (cx.prior[cs] / cx.prior[cs].sum())[:, None]
            fl = np.floor(exp_ + 1e-9).astype(np.int64)
            r = (tot - fl.sum(0)).astype(int)
            for j in np.where(r > 0)[0]:
                fl[np.argsort(-(exp_[:, j] - fl[:, j]), kind="stable")[: r[j]], j] += 1
            out[cs] += fl
        return out, R, U

    def close_epoch(self):
        """Epoch boundary: turn the epoch's accumulated measurements into what decision makers are shown. Returns
        obs (the planner's observation), n_obs (its belief of the type counts), mh_obs (reported per-type rates),
        lc_obs (usage aggregates as delivered: delayed in report mode), lm (epoch-mean load per UPF) and arr_hat
        (the arrival forecast per visible class)."""
        cx = self.ctx
        if self.acc_k:
            mean_thr = self.acc_thr / self.acc_k; var_thr = self.acc_thr2 / self.acc_k - mean_thr ** 2
            nn = np.maximum(self.acc_n / self.acc_k, 0.0); tot_n = nn.sum(1)
            self.m_hat = np.where(tot_n > 0.5, mean_thr.sum(1) / np.maximum(tot_n, 1e-9), self.m_hat)
            vv = np.where(nn > 0.5, np.maximum(var_thr, 0.0) / np.maximum(nn, 1e-9), 0.0)
            self.v_hat = np.where(tot_n > 0.5, (vv * nn).sum(1) / np.maximum(tot_n, 1e-9), self.v_hat)
            lm = self.acc_load / self.acc_k
            self.ls_m = self.acc_ls / self.acc_k; self.lmax_m = self.acc_lmax.copy()
            nL = cx.w.traffic.n_localities                    # per-locality demand, all UPFs (PFCP usage)
            self.loc_s = np.bincount(cx.w.locality, weights=nn.sum(1), minlength=nL)
            self.loc_t = np.bincount(cx.w.locality, weights=np.maximum(mean_thr, 0.0).sum(1), minlength=nL)
            # per (visible class, site) epoch-mean load, session and throughput terms (PFCP usage reports)
            ls_cj = 100.0 * cx.W_S * nn / cx.w.s_cap[None, :]
            lt_cj = 100.0 * cx.W_T * cx.kq[:, None] * np.maximum(mean_thr, 0) / cx.w.t_cap[None, :]
            nS = int(cx.w.upf_site.max()) + 1
            self.vs_ls = np.zeros((cx.V, nS)); self.vs_lt = np.zeros((cx.V, nS))
            for s_ in range(nS):
                cols = cx.w.upf_site == s_
                self.vs_ls[:, s_] = np.bincount(cx.w.bundle, weights=ls_cj[:, cols].sum(1), minlength=cx.V)
                self.vs_lt[:, s_] = np.bincount(cx.w.bundle, weights=lt_cj[:, cols].sum(1), minlength=cx.V)
            self.arr_hist.append(self.arr_epoch.copy())
            cnt_ep = nn.sum(0)
            if cx.rep:                                        # usage reports: per-class mean rate
                tn = np.bincount(cx.w.bundle, weights=tot_n, minlength=cx.V)
                tt = np.bincount(cx.w.bundle, weights=np.maximum(mean_thr, 0.0).sum(1), minlength=cx.V)
                self.m_vis = np.where(tn > 0.5, tt / np.maximum(tn, 1e-9), self.m_vis)
                # [IF:S4] every usage-derived aggregate reaches decision makers d_u after it was measured
                #: per-type rates and variances, per-class rates, locality
                # demand for the forecaster, class-by-site load terms for MPC-J. Report error applies to all.
                self.usage_q.append((self.clock.t, dict(m_hat=self.m_hat * self.noise(cx.C), v_hat=self.v_hat * self.noise(cx.C) ** 2,
                                        m_vis=self.m_vis * self.noise(cx.V), loc_s=self.loc_s, loc_t=self.loc_t * self.noise(nL),
                                        vs_ls=self.vs_ls, vs_lt=self.vs_lt * self.noise(self.vs_lt.shape))))
        else:
            lm = self.plant.load.copy(); cnt_ep = self.plant.n.sum(0).astype(float)
        if cx.rep:                                            # load reports, with error; per-session load per UPF
            lm = lm * self.noise(cx.M)
            ps = np.where(cnt_ep >= 1.0, lm / np.maximum(cnt_ep, 1.0), np.nan)
            for s_ in range(int(cx.w.upf_site.max()) + 1):
                cols = cx.w.upf_site == s_
                if np.isfinite(ps[cols]).any():
                    ps[cols & ~np.isfinite(ps)] = np.nanmean(ps[cols])
            self.ps_rep = np.where(np.isfinite(ps), ps, np.nanmean(ps) if np.isfinite(ps).any() else 0.0)
        arr_hat = np.array(self.arr_hist[-3:]).mean(0) if self.arr_hist else np.array([self.plant.n[s].sum() for s in cx.sib]) * 0.0
        if cx.rep:
            if not cx.never_rep:                              # the cohort QU epochs old is now classified
                self.plant.ucur[0] = (self.plant.ucur[0] + 1) % cx.QU; self.plant.ur[self.plant.ucur[0]] = 0
            n_obs, _, _ = self.belief()
            while self.usage_q and self.usage_q[0][0] <= self.clock.t - cx.d_u + 1e-9:  # latest aggregates at least d_u old
                self.usage_last[0] = self.usage_q.pop(0)
            us = self.usage_last[0]
            if us is not None:
                t_obs = us[0]; u_ = us[1]
                mh_obs, vh_obs = u_["m_hat"], u_["v_hat"]
                self.unit_rep = self.plant.unit_of(u_["m_vis"])
                lc_obs = dict(t_obs=t_obs, loc_s=u_["loc_s"], loc_t=u_["loc_t"], vs_ls=u_["vs_ls"],
                              vs_lt=u_["vs_lt"])
            else:                                          # nothing reported yet: priors only
                mh_obs, vh_obs = cx.w.m0.copy(), cx.w.s0 ** 2
                lc_obs = dict(t_obs=None, loc_s=None, loc_t=None, vs_ls=None, vs_lt=None)
        else:
            n_obs = self.plant.n
            mh_obs, vh_obs = self.m_hat, self.v_hat
            lc_obs = dict(t_obs=self.clock.t, loc_s=self.loc_s, loc_t=self.loc_t, vs_ls=self.vs_ls, vs_lt=self.vs_lt)
        # [IF:S5] epoch-mean measurements handed to planners and count controllers
        obs = Obs(self.clock.t, n_obs.copy(), mh_obs * cx.kq, vh_obs * cx.kq ** 2, arr_hat, lm, np.zeros(cx.M), self.pool.accept.copy())
        if cx.debug is not None:
            cx.debug.append(dict(t=self.clock.t, n=self.plant.n.copy(), n_obs=n_obs.copy(), m_hat_raw=self.m_hat.copy(), m_hat_obs=mh_obs.copy(),
                              v_hat_obs=np.array(vh_obs, float).copy(),
                              unrep=self.plant.unreported() if cx.rep else np.zeros_like(self.plant.n)))
        return obs, n_obs, mh_obs, lc_obs, lm, arr_hat

    def reset_epoch(self):
        """Start accumulating a new epoch's measurements."""
        self.acc_thr[:] = 0; self.acc_thr2[:] = 0; self.acc_n[:] = 0; self.acc_k = 0; self.acc_load[:] = 0; self.acc_ls[:] = 0; self.acc_lmax[:] = 0
        self.arr_epoch[:] = 0

    def refresh_views(self):
        """Load reports to the SMFs [IF:S3]: every report period, a snapshot of each UPF's load (with report error; raw,
        smoothed or rate-smoothed) that the SMFs' views start from."""
        cx = self.ctx
        if cx.tau <= 0 or self.clock.t - self.snap_t >= cx.tau:
            load_t = self.plant.load  # true load; the report adds error in report mode
            self.plant.load = self.plant.load * self.noise(cx.M) if cx.rep else self.plant.load
            vt = cx.smf.cfg.view_tau_s if cx.smf.cfg.view != "raw" else 0.0   # EWMA time constant of the view;
            ls_v = 100.0 * cx.W_S * self.plant.n.sum(0) / cx.w.s_cap  # the session term is known exactly (SMF placed them)
            if cx.smf.cfg.view == "rate":
                # smooth the per-session throughput term and multiply by the exact session count, so the
                # deterministic growth of a filling UPF is not lagged (only the burst noise is smoothed)
                cnt_v = self.plant.n.sum(0).astype(float)
                r_now = np.where(cnt_v > 0, (self.plant.load - ls_v) / np.maximum(cnt_v, 1.0), np.nan)
                if vt > 0 and self.snap_t > -1e17:
                    a_v = np.exp(-(self.clock.t - self.snap_t) / vt)
                    keep = (self.pool.st == SERVE) & np.isfinite(self.snap_r) & np.isfinite(r_now)
                    self.snap_r = np.where(keep, a_v * self.snap_r + (1 - a_v) * r_now, np.where(np.isfinite(r_now), r_now, self.snap_r))
                else:
                    self.snap_r = np.where(np.isfinite(r_now), r_now, self.snap_r)
                self.snap_thr = np.where(cnt_v > 0, np.nan_to_num(self.snap_r) * cnt_v, 0.0)
            elif vt > 0 and self.snap_t > -1e17:
                a_v = np.exp(-(self.clock.t - self.snap_t) / vt)
                self.snap_thr = np.where(self.pool.st == SERVE, a_v * self.snap_thr + (1 - a_v) * (self.plant.load - ls_v), self.plant.load - ls_v)
            else:
                self.snap_thr = self.plant.load - ls_v
            self.snap_load = ls_v + self.snap_thr
            self.snap_cnt = self.plant.n.sum(0).astype(float); self.snap_t = self.clock.t
            for o in self.placer.own:
                o[:] = 0
            self.plant.load = load_t

    def accumulate(self):
        """Add this step's counts, throughput and load to the epoch's accumulators."""
        self.acc_thr += self.plant.thr; self.acc_thr2 += self.plant.thr ** 2; self.acc_n += self.plant.n; self.acc_k += 1
        self.acc_load += self.plant.load
        self.acc_ls += 100.0 * self.ctx.W_S * self.plant.n.sum(0) / self.ctx.w.s_cap; self.acc_lmax = np.maximum(self.acc_lmax, self.plant.load)
