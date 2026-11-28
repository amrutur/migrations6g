"""Demand and session-lifetime plant -- the implementation of docs/workload_model.md.

Per session-class i (whole PDU sessions; one locality each), heaviness type h and dwell branch k:

    sessions     s_i(k+1) = s_i(k) + A_i(k) - D_i(k)
                 A: arrivals in the step still alive at its end (non-homogeneous Poisson, rate lambda_i(t));
                 D: sessions alive at step start that ended in the step (exact survival exp(-dt/H_k)).
    dwell        bimodal hyperexponential: branch k has share q_k and mean H_k (default 30 min / 24 h).
    throughput   t_i(k) = u_i(k) * V_i(k),  u_i = r_i * a_l(t) * eps_l(t),  V_i = sum_h h * s_{i,h}
    daily cycle  D_l(t) = R^{g_type(t)} * w_l * rush_l(t); count carries D^beta, activity D^(1-beta).
                 lambda is back-solved (FFT over the periodic day) so the realised occupancy follows c = D^beta;
                 lambda is clipped at 0 when the target is infeasible, and the realised profile is reported.
    noise        exact OU in log activity (persistent + fast), step-averaged, common + per-locality parts.

Every step logs the three terms of Delta t (surviving-rate change, arrivals, departures); they sum exactly.
All discretisations are exact for any dt (no dt/H cap: see the SessionModel note in the spec, section 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import norm

DAY = 86400.0

# Daily log-profile templates: (hour, relative level) knots, periodic cubic spline, rescaled to range [0, 1].
# Timings from Wang et al. IMC 2015 (trough 04-05 h, residential peak ~21:30), Nokia 2016 (evening busy hour),
# Ericsson MR 2023 (dense-urban midday peak); intermediate levels are [ASSUMED] shape choices.
TEMPLATES = {
    "residential": ((4.5, 0.0), (8.0, 0.45), (12.5, 0.70), (17.0, 0.80), (20.5, 1.0), (23.5, 0.60)),
    "business":    ((2.0, 0.12), (4.5, 0.0), (8.0, 0.50), (13.0, 1.0), (17.0, 0.72), (20.5, 0.55), (23.5, 0.30)),
}


def daily_template(kind: str, n: int = 1440) -> np.ndarray:
    """g(t) on n equally spaced points of one day, min 0, max 1 (exactly)."""
    kn = TEMPLATES[kind]
    h = np.array([k[0] for k in kn] + [kn[0][0] + 24.0])
    v = np.array([k[1] for k in kn] + [kn[0][1]])
    g = CubicSpline(h, v, bc_type="periodic")((np.arange(n) * 24.0 / n - h[0]) % 24.0 + h[0])
    return (g - g.min()) / (g.max() - g.min())


@dataclass
class DwellLaw:
    """Hyperexponential dwell: branch k exponential with mean means_s[k], chosen with probability shares[k]."""
    shares: tuple = (0.2, 0.8)
    means_s: tuple = (1800.0, 86400.0)

    def __post_init__(self):
        self.q = np.asarray(self.shares, float) / np.sum(self.shares)
        self.H = np.asarray(self.means_s, float)

    @property
    def mean(self) -> float:
        return float(self.q @ self.H)

    @property
    def scv(self) -> float:
        """Squared coefficient of variation (1 for exponential)."""
        return float(2.0 * (self.q @ self.H ** 2) / self.mean ** 2 - 1.0)

    def survive(self, dt: float) -> np.ndarray:
        """Per-branch probability that a session alive now is alive after dt."""
        return np.exp(-dt / self.H)

    def arrival_survive(self, dt: float) -> np.ndarray:
        """Per-branch fraction of arrivals uniform in a step of length dt still alive at its end."""
        x = dt / self.H
        return np.where(x < 1e-9, 1.0 - x / 2.0, -np.expm1(-x) / np.maximum(x, 1e-300))

    def transfer(self, f_hz: np.ndarray) -> np.ndarray:
        """Per-branch occupancy transfer function lambda -> s_k: q_k H_k / (1 + i 2 pi f H_k), shape (K, F)."""
        return (self.q * self.H)[:, None] / (1.0 + 2j * np.pi * f_hz[None, :] * self.H[:, None])

    def residual_mean(self) -> float:
        """Mean remaining life of a stationary population (= E[H^2] / (2 E[H])); drives drain by attrition."""
        return float((self.q @ (2.0 * self.H ** 2)) / (2.0 * self.mean))


@dataclass
class Heaviness:
    """Lognormal per-session volume multiplier (E[h] = 1), discretised into types by probability bins.
    Each type's h is the conditional mean of the lognormal within its bin, so E[h] = 1 is exact."""
    sigma: float = 1.0
    probs: tuple = (0.5, 0.4, 0.09, 0.01)

    def __post_init__(self):
        p = np.asarray(self.probs, float); self.p = p / p.sum()
        edges = np.concatenate([[0.0], np.cumsum(self.p)]); edges[-1] = 1.0
        z = norm.ppf(np.clip(edges, 0.0, 1.0))
        mass = norm.cdf(z[1:] - self.sigma) - norm.cdf(z[:-1] - self.sigma)   # E[X; bin] with E[X] = 1
        self.h = mass / self.p


@dataclass
class NoiseSpec:
    """Log-activity noise: persistent + fast OU components, each a common part plus a per-locality part with
    correlation rho_loc. Defaults: Milan-fitted persistent component (one point of the sweep), fast bound."""
    tau_slow_s: float = 45525.0
    sd_slow: float = 0.1162
    tau_fast_s: float = 60.0
    sd_fast: float = 0.0065
    rho_loc: float = 0.9


@dataclass
class ClassSpec:
    locality: int
    s_bar: float                 # mean active PDU sessions
    r_bar: float                 # mean per-session rate (activity mean 1), e.g. Mbit/s


@dataclass
class DemandSpec:
    classes: list
    loc_types: list              # per locality: "residential" | "business"
    loc_weight: np.ndarray | None = None    # per-locality demand multiplier (default 1)
    loc_shift_h: tuple | None = None        # per-locality shift of the daily template (h, later = positive)
    beta: float = 0.1            # share of the daily log-swing carried by the session count
    peak_trough: float = 6.0     # R
    dwell: DwellLaw = field(default_factory=DwellLaw)
    heaviness: Heaviness = field(default_factory=Heaviness)
    noise: NoiseSpec | None = field(default_factory=NoiseSpec)
    rushes: tuple = ()           # (locality list, t0_s, t1_s, factor[, ramp_s]) multiplying D
    dt: float = 60.0
    grid_s: float = 60.0         # profile resolution
    horizon_s: float = 2 * DAY   # profiles are precomputed over this span (periodic day + rushes)


def _ou_avg_factor(tau, dt):
    x = tau / dt
    return 2.0 * x * x * (1.0 / x - 1.0 + np.exp(-1.0 / x))


class DemandPlant:
    """Aggregate plant over (class, heaviness type, dwell branch). Placement simulators may hold their own
    per-UPF copies of the counts and use `survive_prob`, `arrival_draw` and `unit_rate` directly."""

    def __init__(self, spec: DemandSpec, seed: int = 0, rngs: dict | None = None):
        """rngs: separate generators {"initial", "arrivals", "activity"} (upfsim.streams); default: one generator
        from `seed` for all three (and for step())."""
        self.sp = spec; self.rng = np.random.default_rng(seed)
        rngs = rngs or {}
        self.rng_init = rngs.get("initial", self.rng); self.rng_arr = rngs.get("arrivals", self.rng)
        self.rng_act = rngs.get("activity", self.rng)
        self.nC = len(spec.classes); self.nL = len(spec.loc_types)
        self.loc = np.array([c.locality for c in spec.classes])
        self.s_bar = np.array([c.s_bar for c in spec.classes], float)
        self.r_bar = np.array([c.r_bar for c in spec.classes], float)
        self.hv = spec.heaviness; self.dw = spec.dwell
        self._build_profiles()
        self.t = 0.0; self.k = 0
        self._init_population()
        self._init_noise()
        self.u = self.unit_rate(self.t)

    # ---------------- profiles and the arrival back-solve ----------------
    def _build_profiles(self):
        sp = self.sp; g = sp.grid_s
        n = int(round(sp.horizon_s / g)); self.tg = np.arange(n) * g
        per_day = int(round(DAY / g))
        w = np.ones(self.nL) if sp.loc_weight is None else np.asarray(sp.loc_weight, float)
        A = np.log(sp.peak_trough)
        D = np.empty((self.nL, n))
        for l, typ in enumerate(sp.loc_types):
            g_day = daily_template(typ, per_day)
            if sp.loc_shift_h is not None and sp.loc_shift_h[l]:
                g_day = np.roll(g_day, int(round(sp.loc_shift_h[l] * 3600.0 / g)))
            day = np.exp(A * g_day)
            D[l] = np.tile(day / day.mean(), n // per_day + 1)[:n] * w[l]
        for rush in sp.rushes:
            locs, t0, t1, fac = rush[:4]
            ramp = float(rush[4]) if len(rush) > 4 else 0.0
            if ramp <= 0:                                      # step (the default)
                m = (self.tg >= t0) & (self.tg < t1)
                D[np.ix_(list(locs), np.where(m)[0])] *= fac
            else:                                              # linear rise over [t0-ramp, t0), full height on
                tg = self.tg                                   # [t0, t1), linear fall over [t1, t1+ramp)
                h = np.clip(np.minimum((tg - (t0 - ramp)) / ramp, ((t1 + ramp) - tg) / ramp), 0.0, 1.0)
                D[list(locs)] *= (1.0 + (fac - 1.0) * h)[None, :]
        self.D = D
        c = D ** sp.beta; a = D ** (1.0 - sp.beta)
        self.c_target = c / c.mean(1, keepdims=True)          # occupancy profile, mean 1
        self.a = a / a.mean(1, keepdims=True)                  # activity profile, mean 1
        # back-solve lambda per locality (unit mean occupancy): S(f) = Lambda(f) * sum_k G_k(f)
        f = np.fft.rfftfreq(n, d=g)
        G = self.dw.transfer(f).sum(0)
        lam = np.fft.irfft(np.fft.rfft(self.c_target, axis=1) / G[None, :], n=n, axis=1)
        self.infeasible = float((lam < 0).mean())
        self.lam_unit = np.maximum(lam, 0.0)                   # per unit mean occupancy (1/s)
        Sk = np.fft.irfft(np.fft.rfft(self.lam_unit, axis=1)[:, None, :] * self.dw.transfer(f)[None], n=n, axis=2)
        self.occ_branch = np.maximum(Sk, 0.0)                  # realised per-branch occupancy (L, K, n)
        self.c_real = self.occ_branch.sum(1)

    def _at(self, arr, t):
        i = int(t // self.sp.grid_s) % arr.shape[-1]
        return arr[..., i]

    def arrival_rate(self, t: float) -> np.ndarray:
        """lambda_i(t) (sessions/s) per class."""
        return self.s_bar * self._at(self.lam_unit, t)[self.loc]

    # ---------------- sessions ----------------
    def _init_population(self):
        occ = self._at(self.occ_branch, 0.0)[self.loc]         # (C, K) realised branch occupancy at t=0
        mean = self.s_bar[:, None, None] * self.hv.p[None, :, None] * occ[:, None, :]
        self.n = self.rng_init.poisson(mean).astype(np.int64)  # (C, Htypes, K)

    def survive_prob(self) -> np.ndarray:
        return self.dw.survive(self.sp.dt)

    def arrival_draw(self, t: float) -> np.ndarray:
        """Arrivals in [t, t+dt) alive at the step end, by (class, type, branch); lambda at the step midpoint."""
        lam = self.arrival_rate(t + 0.5 * self.sp.dt)
        mean = (lam * self.sp.dt)[:, None, None] * self.hv.p[None, :, None] \
            * (self.dw.q * self.dw.arrival_survive(self.sp.dt))[None, None, :]
        return self.rng_arr.poisson(mean)

    # ---------------- throughput ----------------
    def _init_noise(self):
        ns = self.sp.noise
        if ns is None:
            self.z = None; return
        self.tau = np.array([ns.tau_slow_s, max(ns.tau_fast_s, 1e-9)])
        self.sd = np.array([ns.sd_slow, ns.sd_fast])
        self.z = self.rng_act.standard_normal((2, self.nL + 1)) * self.sd[:, None]   # col 0 common, 1.. local

    def _noise_mult(self) -> np.ndarray:
        """Per-locality step-averaged multiplier with mean 1."""
        ns = self.sp.noise
        if ns is None:
            return np.ones(self.nL)
        dt = self.sp.dt
        a = np.exp(-dt / self.tau)[:, None]
        sd_eff = (self.sd * np.sqrt(_ou_avg_factor(self.tau, dt)))[:, None]
        self.z = a * self.z + sd_eff * np.sqrt(1 - a ** 2) * self.rng_act.standard_normal(self.z.shape)
        r = ns.rho_loc
        logm = (np.sqrt(r) * self.z[:, :1] + np.sqrt(1 - r) * self.z[:, 1:]).sum(0)
        return np.exp(logm - 0.5 * float((sd_eff[:, 0] ** 2).sum()))

    def unit_rate(self, t: float, eps: np.ndarray | None = None) -> np.ndarray:
        """u_i = r_i * a_l(t) * eps_l per class (rate of one h = 1 session)."""
        e = np.ones(self.nL) if eps is None else eps
        return self.r_bar * (self._at(self.a, t) * e)[self.loc]

    # ---------------- one step ----------------
    def step(self) -> dict:
        dt = self.sp.dt; h = self.hv.h
        surv = self.rng.binomial(self.n, self.survive_prob()[None, None, :])
        dep = self.n - surv
        arr = self.arrival_draw(self.t)
        V0 = (self.n.sum(2) * h).sum(1)
        u0 = self.u
        self.n = surv + arr
        self.t += dt; self.k += 1
        self.u = self.unit_rate(self.t, self._noise_mult())
        Vs = (surv.sum(2) * h).sum(1)
        term_rate = (self.u - u0) * Vs
        term_arr = self.u * (arr.sum(2) * h).sum(1)
        term_dep = -u0 * (dep.sum(2) * h).sum(1)
        V1 = (self.n.sum(2) * h).sum(1)
        return dict(t=self.t, sessions=self.n.sum((1, 2)).astype(float), throughput=self.u * V1,
                    arrivals=arr.sum((1, 2)), departures=dep.sum((1, 2)),
                    dt_terms=np.stack([term_rate, term_arr, term_dep]), throughput_prev=u0 * V0)
