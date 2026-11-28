"""Traffic: who arrives, with what class, heaviness type and lifetime branch, and how active they are.

A TrafficSpec knows localities and session classes; it knows nothing of sites, UPFs or policies. The realised draw
(arrivals, activity noise) comes from upfsim.demand.DemandPlant(spec.demand, seed); the model is documented in
docs/workload_model.md.

Indexing. Visible class v = (locality, session type), v = locality * n_types + type. Hidden class
c = (v, heaviness type u), c = v * n_heavy + u. The per-class arrays below are indexed by c.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import TYPES
from .demand import ClassSpec, DemandPlant, DemandSpec, DwellLaw, Heaviness, NoiseSpec

KEYS = {"total_sessions", "localities", "session_types", "profile", "lifetime", "heaviness", "noise", "cpu_spread", "events",
        "trace"}
CLASS_KEYS = {"name", "share", "mean", "on_frac", "corr_s", "max_latency_ms", "pinned", "critical", "pkt_bytes"}


@dataclass
class TrafficSpec:
    demand: DemandSpec                 # profiles, lifetimes, heaviness, noise: what DemandPlant draws from
    bundle: np.ndarray                 # (C,) session bundle (locality, session type) of each hidden class
    locality: np.ndarray               # (C,) origin locality
    max_latency: np.ndarray            # (C,) data-plane latency budget (ms); inf: any site connected to the locality
    pinned: np.ndarray                 # (C,) may be anchored only at its locality's home site
    critical: np.ndarray               # (C,) counted in the QoS measure
    hfac: np.ndarray                   # (C,) heaviness multiplier h_u
    m0: np.ndarray                     # (C,) mean per-session rate at activity 1 (= class mean x h_u)
    s0: np.ndarray                     # (C,) per-session ON/OFF rate sd at activity 1
    tcorr: np.ndarray                  # (C,) burst correlation time (s)
    cpu_int: np.ndarray                # (C,) CPU per unit throughput (traffic-weighted mean 1)
    n_bar: np.ndarray                  # (V,) mean active sessions per visible class
    locality_names: tuple = ()
    heaviness_redraw_s: float = None   # mean time a session keeps its heaviness type (None: for life)
    prof: DemandPlant = field(default=None, repr=False)   # deterministic profiles: what a calendar forecast knows

    @property
    def C(self):
        return len(self.bundle)

    @property
    def V(self):
        return int(self.bundle.max()) + 1

    @property
    def n_localities(self):
        return len(self.demand.loc_types)

    @property
    def hold(self):
        """(C,) mean dwell, for policies with an exponential-survival model (TwoTier). In the stationary
        population the per-session departure hazard is arrivals / population = 1 / mean dwell."""
        return np.full(self.C, self.demand.dwell.mean)

    def modulation(self, t):
        """Known-calendar (count factor, activity factor) per hidden class: what a calendar forecast knows."""
        loc = self.locality
        return self.prof._at(self.prof.c_real, t)[loc], self.prof._at(self.prof.a, t)[loc]


KIND_BUDGET = {"region": None, "neigh": 8, "edge": 2, "pinned": None}    # ms, on the default chain (1 + 5 per hop)


def default_classes():
    return [dict(name=nm, share=sh, mean=m, on_frac=q, corr_s=tc, max_latency_ms=KIND_BUDGET[kind],
                 pinned=kind == "pinned", critical=crit) for (nm, sh, m, q, tc, _hold, kind, crit) in TYPES]


def from_config(sec: dict, dt=10.0, duration_h=30.0) -> "TrafficSpec":
    """Build a TrafficSpec from a traffic section (configs/traffic/*.yaml)."""
    unknown = set(sec) - KEYS
    if unknown:
        raise KeyError(f"traffic: unknown key(s) {sorted(unknown)}")
    for cl in sec["session_types"]:
        bad = set(cl) - CLASS_KEYS
        if bad:
            raise KeyError(f"traffic.session_types: unknown key(s) {sorted(bad)} in {cl.get('name')!r}")
    locs = sec["localities"]; names = [lc.get("name", f"l{i}") for i, lc in enumerate(locs)]
    if len(set(names)) != len(names):
        raise ValueError("traffic: locality names must be unique")
    shift = [float(lc.get("peak_shift_h") or 0.0) for lc in locs]
    rushes = []
    for ev in sec.get("events") or []:
        loc = ev["locality"]
        li = loc if isinstance(loc, int) else names.index(loc)
        w0, w1 = ev["window_h"]; ramp = 60.0 * float(ev.get("ramp_min") or 0.0)
        rushes.append(((li,), w0 * 3600.0, w1 * 3600.0, ev["factor"]) + ((ramp,) if ramp else ()))
    lt, hv, pr = sec["lifetime"], sec["heaviness"], sec["profile"]
    noise = dict(sec["noise"]) if sec.get("noise") else None
    rho = noise.pop("rho_loc", 0.9) if noise else 0.9
    ts = build_traffic(total_sessions=sec["total_sessions"], loc_weights=[lc["weight"] for lc in locs],
                       loc_types=tuple(lc["type"] for lc in locs), classes=sec["session_types"], beta=pr["beta"],
                       peak_trough=pr["peak_trough"],
                       dwell=(lt["short_share"], lt["short_mean_s"], lt["long_mean_s"]), sigma_h=hv["sigma"],
                       heaviness_probs=hv["probs"], noise=noise, rho_loc=rho, rushes=tuple(rushes),
                       peak_shift_h=shift if any(shift) else None, heaviness_redraw_h=hv.get("redraw_h"),
                       cpu_spread=float(sec.get("cpu_spread", 1.0)), dt=dt, duration_h=duration_h)
    ts.locality_names = tuple(names)
    ts.session_type_rows = [dict(name=c["name"]) for c in sec["session_types"]]
    return ts


def build_traffic(*, total_sessions, loc_weights, loc_types, classes=None, beta=0.1, peak_trough=6.0,
                  dwell=(0.2, 1800.0, 86400.0), sigma_h=1.0, heaviness_probs=(0.5, 0.4, 0.09, 0.01),
                  noise="default", rho_loc=0.9, rushes=(), peak_shift_h=None, heaviness_redraw_h=None,
                  cpu_spread=1.0, dt=10.0, duration_h=30.0) -> TrafficSpec:
    """Session classes per locality and their demand law.

    total_sessions: mean active sessions in the region, split over localities by loc_weights and over session
    types by their share. classes: list of dicts {name, share, mean, on_frac, corr_s, max_latency_ms, pinned,
    critical, pkt_bytes}; default upfsim.constants.TYPES. noise: "default", None, or a dict of NoiseSpec fields.
    rushes: ((locality list, t0_s, t1_s, factor[, ramp_s]), ...). cpu_spread: ratio of the most to the least
    CPU-intensive class (set by the class's typical packet size); 1 = one intensity for all."""
    classes = default_classes() if classes is None else classes
    W = np.asarray(loc_weights, float); L_ = len(W)
    if len(loc_types) != L_:
        raise ValueError(f"site_types has {len(loc_types)} entries for {L_} sites")
    if peak_shift_h is not None and len(peak_shift_h) != L_:
        raise ValueError(f"peak_shift_h has {len(peak_shift_h)} entries for {L_} sites")
    hv = Heaviness(sigma_h, tuple(heaviness_probs)); KH = len(hv.p)
    q_s, H_s, H_l = dwell
    rows = []
    for loc in range(L_):
        for cl in classes:
            share, m, q, tc = cl["share"], cl["mean"], cl["on_frac"], cl["corr_s"]
            N_v = total_sessions * share * W[loc] / W.sum()
            p = m / q
            ml = cl.get("max_latency_ms")
            rows.append(dict(loc=loc, lat=np.inf if ml is None else float(ml), pin=bool(cl.get("pinned", False)),
                             crit=bool(cl["critical"]), N=N_v, m=m, sd=p * np.sqrt(q * (1 - q)), tc=tc))
    V = len(rows)
    if noise == "default":
        ns = NoiseSpec(rho_loc=rho_loc)
    elif noise is None:
        ns = None
    elif isinstance(noise, dict):
        ns = NoiseSpec(**{"rho_loc": rho_loc, **noise})
    else:
        ns = noise
    demand = DemandSpec(classes=[ClassSpec(r["loc"], r["N"], r["m"]) for r in rows],
                        loc_types=list(loc_types), beta=beta, peak_trough=peak_trough,
                        loc_shift_h=None if peak_shift_h is None else tuple(float(x) for x in peak_shift_h),
                        dwell=DwellLaw((q_s, 1 - q_s), (H_s, H_l)), heaviness=hv, noise=ns, rushes=tuple(rushes),
                        dt=dt, grid_s=60.0, horizon_s=max(2.0, np.ceil((duration_h + 1) / 24.0)) * 86400.0)
    vis = np.repeat(np.arange(V), KH)
    hfac = np.tile(hv.h, V)
    cpu_v = np.ones(V)
    if cpu_spread and cpu_spread > 1.0:
        Lb = np.array([float(classes[i % len(classes)].get("pkt_bytes", 1000.0)) for i in range(V)])
        if Lb.max() > Lb.min():
            g = np.log(cpu_spread) / np.log(Lb.max() / Lb.min())
            raw = (Lb.max() / Lb) ** g                           # max/min = cpu_spread exactly
            wt = np.array([r["N"] * r["m"] for r in rows])
            cpu_v = raw / ((wt * raw).sum() / wt.sum())
    ts = TrafficSpec(demand=demand, bundle=vis,
                     locality=np.array([rows[v]["loc"] for v in vis]),
                     max_latency=np.array([rows[v]["lat"] for v in vis]),
                     pinned=np.array([rows[v]["pin"] for v in vis]),
                     critical=np.array([rows[v]["crit"] for v in vis]),
                     hfac=hfac,
                     m0=np.array([rows[v]["m"] for v in vis]) * hfac,
                     s0=np.array([rows[v]["sd"] for v in vis]) * hfac,
                     tcorr=np.array([rows[v]["tc"] for v in vis]),
                     cpu_int=cpu_v[vis],
                     n_bar=np.array([r["N"] for r in rows]),
                     heaviness_redraw_s=None if heaviness_redraw_h is None else 3600.0 * float(heaviness_redraw_h))
    ts.prof = DemandPlant(demand, seed=0)
    return ts
