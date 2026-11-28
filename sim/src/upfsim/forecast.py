"""Demand models for the MPCs: CalendarModel (labelled oracle reference) and FittedModel (fitted online)."""
from __future__ import annotations

import numpy as np


class CalendarModel:
    """Perfect-shape forecast: ratios read from the plant's deterministic profile (daily cycle AND any rush).
    An oracle -- kept only as the 'perfect forecast' reference."""
    name = "cal"

    def __init__(self, w, epoch=60.0):
        self.w, self.epoch = w, epoch

    def observe(self, lc):
        pass

    def ratios(self, t, loc, xs):
        cs = self.w.locality == loc
        c0, a0 = self.w.modulation(t)
        out = []
        for x in xs:
            c1, a1 = self.w.modulation(t + x * self.epoch)
            out.append((c1[cs].mean() / c0[cs].mean(), (c1 * a1)[cs].mean() / (c0 * a0)[cs].mean()))
        r = np.array(out)
        return r[:, 0], r[:, 1]                                   # count ratio, throughput ratio


class FittedModel:
    """Fit-then-predict on each locality's MEASURED demand (sessions, throughput of its classes, epoch means):
    log-space regression on diurnal Fourier terms (3 harmonics) + AR(p) on the residual -- the vectorised
    equivalent of ExogForecaster(CalendarFeatures(diurnal only), base_factory=AR). Refit every `refit` epochs
    on a rolling window; until `min_train` epochs of history exist it predicts persistence (ratio 1)."""
    name = "fit"

    def __init__(self, epoch=60.0, harmonics=3, p=12, window_days=2.0, min_train_days=1.0, refit=1):
        self.epoch, self.Kh, self.p, self.refit = epoch, harmonics, p, refit
        self.win = int(window_days * 86400 / epoch); self.min_train = int(min_train_days * 86400 / epoch)
        self.t, self.hist, self._fit, self._k = [], [], {}, 0

    def _F(self, t):
        ph = 2 * np.pi * (np.asarray(t, float) % 86400.0) / 86400.0
        cols = [np.ones_like(ph)]
        for k in range(1, self.Kh + 1):
            cols += [np.cos(k * ph), np.sin(k * ph)]
        return np.column_stack(cols)

    def observe(self, lc):
        """lc: loc_s, loc_t measured at lc["t_obs"] (report mode: d_u before now; default: lc["t"]). An observation
        already seen (same measurement time) is ignored."""
        if lc.get("loc_s") is None:
            return
        t_obs = lc.get("t_obs", lc["t"])
        t_obs = lc["t"] if t_obs is None else t_obs
        if self.t and t_obs <= self.t[-1]:
            return
        self.t.append(t_obs); self.hist.append(np.stack([lc["loc_s"], lc["loc_t"]], 1))   # (nL, 2)
        self._k += 1
        if self._k % self.refit == 0:
            self._fit = {}

    def _fitted(self, loc):
        if loc not in self._fit:
            t = np.array(self.t[-self.win:]); Y = np.log(np.maximum(np.array(self.hist[-self.win:])[:, loc], 1e-9))
            F = self._F(t); B = np.linalg.lstsq(F, Y, rcond=None)[0]
            R = Y - F @ B; mu = R.mean(0); Rc = R - mu; T, p = len(R), min(self.p, len(R) // 2)
            coef = np.zeros((2, p))
            for d in range(2):
                lags = np.column_stack([Rc[p - 1 - k: T - 1 - k, d] for k in range(p)])
                coef[d] = np.linalg.lstsq(lags, Rc[p:, d], rcond=None)[0]
                # stability: iterated hundreds of steps (6 h tail), an AR with a root on/outside the unit circle
                # explodes. Shrink the polynomial (a_k -> a_k rho^k scales every root by rho) to radius <= 0.99.
                comp = np.zeros((p, p)); comp[0] = coef[d]; comp[1:, :-1] = np.eye(p - 1)
                r = float(np.max(np.abs(np.linalg.eigvals(comp)))) if p > 1 else abs(coef[d, 0])
                if r > 0.99:
                    coef[d] *= (0.99 / r) ** np.arange(1, p + 1)
            self._fit[loc] = (B, mu, coef, Rc[-p:].copy(), t[-1], Y[-1], Rc.min(0), Rc.max(0))
        return self._fit[loc]

    def forecast(self, loc, steps):
        """Absolute forecasts (steps, 2) at 1..steps epochs after the last observation."""
        B, mu, coef, tail, t_last, _, rlo, rhi = self._fitted(loc)
        p = coef.shape[1]; buf = list(tail); res = []
        for _ in range(steps):
            lags = np.array([buf[-(k + 1)] for k in range(p)])
            nxt = np.clip(np.sum(coef.T * lags, axis=0), rlo, rhi)   # never beyond the residuals ever seen
            buf.append(nxt); res.append(nxt + mu)
        tf = t_last + self.epoch * np.arange(1, steps + 1)
        return np.exp(self._F(tf) @ B + np.array(res))

    def ratios(self, t, loc, xs):
        """Forecast demand xs epochs after t, relative to demand at t. With delayed observations (the last one at
        t_last < t), the level at t is itself forecast: the ratio is F(t + x) / F(t), both from t_last."""
        xs = np.asarray(xs, float)
        if len(self.hist) < self.min_train:
            return np.ones(len(xs)), np.ones(len(xs))
        lag = max(0.0, (t - self.t[-1]) / self.epoch)
        n = int(np.ceil(lag + (xs.max() if len(xs) else 0.0))) + 1
        f = self.forecast(loc, max(n, 1))
        now = np.array(self.hist[-1])[loc]
        if not np.all(np.isfinite(f)):
            return np.ones(len(xs)), np.ones(len(xs))
        grid = np.arange(0, n + 1, dtype=float)
        S = np.concatenate([[now[0]], f[:, 0]]); T = np.concatenate([[now[1]], f[:, 1]])
        s0, t0 = np.interp(lag, grid, S), np.interp(lag, grid, T)
        return np.interp(lag + xs, grid, S) / max(s0, 1e-9), np.interp(lag + xs, grid, T) / max(t0, 1e-9)


def site_localities(w):
    """Per site, the localities whose demand it follows: those it is home to; for a site that is home to none (a
    hub, a national data centre), every locality with a session type that may be anchored there."""
    out = w.__dict__.get("_site_localities")
    if out is None:
        S = int(w.upf_site.max()) + 1
        home = w.topo.home
        out = []
        for s in range(S):
            locs = np.flatnonzero(home == s)
            if len(locs) == 0:
                locs = np.unique(w.locality[w.elig[:, w.upf_site == s].any(1)])
            out.append(locs)
        w._site_localities = out
    return out


def site_ratios(model, w, t, s, xs, lc=None):
    """Forecast ratios (count, throughput) for site s, xs epochs after t: its locality's; with several localities,
    their mean weighted by the latest measured sessions (count) and throughput per locality (equal weights until a
    measurement exists)."""
    locs = site_localities(w)[s]
    if len(locs) == 1:
        return model.ratios(t, int(locs[0]), xs)
    if len(locs) == 0:
        return np.ones(len(xs)), np.ones(len(xs))
    ws = wt = np.ones(len(locs))
    if lc is not None and lc.get("loc_s") is not None:
        ws = np.maximum(np.asarray(lc["loc_s"], float)[locs], 1e-9); wt = np.maximum(np.asarray(lc["loc_t"], float)[locs], 1e-9)
    r = [model.ratios(t, int(loc), xs) for loc in locs]
    cr = sum(w_ * np.asarray(a) for w_, (a, _) in zip(ws, r)) / ws.sum()
    car = sum(w_ * np.asarray(b) for w_, (_, b) in zip(wt, r)) / wt.sum()
    return cr, car
