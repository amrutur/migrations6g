"""Region model: World4 (sites, UPF slots and capacities, session classes, demand plant) and build4."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import SESS_PER_UPF, SITE_W, TYPES
from .demand import ClassSpec, DemandPlant, DemandSpec, DwellLaw, Heaviness, NoiseSpec


@dataclass
class World4:
    s_cap: np.ndarray
    t_cap: np.ndarray
    hard_cap: np.ndarray
    elig: np.ndarray             # (C, M) per hidden class
    vis: np.ndarray              # (C,) visible class
    site: np.ndarray             # (C,) site (locality) of the class
    critical: np.ndarray         # (C,)
    hfac: np.ndarray             # (C,) heaviness factor of the hidden class
    m0: np.ndarray               # (C,) mean per-session rate at activity 1 (= r_v * h)
    s0: np.ndarray               # (C,) per-session on/off rate sd at activity 1
    tcorr: np.ndarray            # (C,) burst correlation time (s)
    upf_site: np.ndarray         # (M,)
    spec: DemandSpec = None
    duration: float = 30 * 3600.0
    warmup: float = 6 * 3600.0
    dt: float = 10.0
    prof: DemandPlant = field(default=None, repr=False)   # deterministic profiles (calendar knowledge)
    site_slots: np.ndarray = None                           # (SITES,) usable slots per site (None: all)
    heaviness_redraw_s: float = None                        # mean time a session keeps its heaviness type (None: life)
    cpu_int: np.ndarray = None                              # (C,) CPU per unit throughput, traffic-weighted mean 1
    w_s: float = 0.4                                        # UpfOI weights: 100 (w_s N/s_cap + w_t T/t_cap)
    w_t: float = 0.6

    @property
    def C(self):
        return len(self.vis)

    @property
    def M(self):
        return len(self.s_cap)

    @property
    def V(self):
        return int(self.vis.max()) + 1

    @property
    def hold(self):
        """(C,) mean dwell, for policies with an exponential-survival model (TwoTier). In the stationary
        population the per-session departure hazard is arrivals / population = 1 / mean dwell."""
        return np.full(self.C, self.spec.dwell.mean)

    def modulation(self, t):
        """Known-calendar (count factor, activity factor) per hidden class -- what a calendar forecast knows."""
        loc = self.site
        return self.prof._at(self.prof.c_real, t)[loc], self.prof._at(self.prof.a, t)[loc]


def build4(*, util=0.55, upf_per_site=8, cap_basis=4, beta=0.1, peak_trough=6.0,
           dwell=(0.2, 1800.0, 86400.0), sigma_h=1.0, noise="default", rho_loc=0.9,
           site_types=("business", "residential", "residential", "residential"),
           surge=(0, 2.0), surge_h=(14.0, 16.0), surge_ramp_s=0.0, duration_h=30.0, warmup_h=6.0, dt=10.0,
           sess_per_upf=SESS_PER_UPF, site_slots=None, cap_factor=None, classes=None, site_weights=None,
           heaviness_probs=(0.5, 0.4, 0.09, 0.01), upfoi_w=(0.4, 0.6), heaviness_redraw_h=None,
           cpu_spread=1.0) -> World4:
    """Region of SITES sites x upf_per_site slots; capacities sized as if `cap_basis` UPFs per site carry the
    mean load at utilisation `util` (as v3). Visible classes = TYPES x sites (v3 shares, on/off burst
    parameters and eligibility kinds); dwell and heaviness follow the demand spec (one law for all classes).
    site_slots: usable UPF slots per site (a capacity-limited edge site); cap_factor: per-site UPF capacity
    multiplier (a mixed fleet: e.g. DPU-offloaded vs software UPFs; homogeneous within a site).
    classes: list of dicts {name, share, mean, on_frac, corr_s, eligibility (region|neigh|edge|pinned), critical};
    default upfsim.constants.TYPES. site_weights: relative demand per site (default SITE_W; its length = number
    of sites). noise: "default", None, or a dict of NoiseSpec fields. upfoi_w: (w_s, w_t).
    cpu_spread: ratio of the most to the least CPU-intensive class (CPU per unit throughput, set by the class's typical
    packet size `pkt_bytes`: smaller packets cost more CPU per byte). 1 = one intensity for all (v4); intensities
    are normalised to a traffic-weighted mean of 1, so capacities keep their meaning on average."""
    if classes is None:
        classes = [dict(name=nm, share=sh, mean=m, on_frac=q, corr_s=tc, eligibility=kind, critical=crit)
                   for (nm, sh, m, q, tc, _hold, kind, crit) in TYPES]
    SITE_W_ = np.asarray(SITE_W if site_weights is None else site_weights, float)
    SITES_ = len(SITE_W_)
    if len(site_types) != SITES_:
        raise ValueError(f"site_types has {len(site_types)} entries for {SITES_} sites")
    ups = upf_per_site; M = SITES_ * ups
    upf_site = np.repeat(np.arange(SITES_), ups)
    hv = Heaviness(sigma_h, tuple(heaviness_probs)); KH = len(hv.p)
    q_s, H_s, H_l = dwell
    vis_rows = []
    for s in range(SITES_):
        for cl in classes:
            share, m, q, tc = cl["share"], cl["mean"], cl["on_frac"], cl["corr_s"]
            kind, crit = cl["eligibility"], bool(cl["critical"])
            N_v = sess_per_upf * SITES_ * cap_basis * share * SITE_W_[s] / SITE_W_.sum()
            p = m / q
            vis_rows.append(dict(site=s, kind=kind, crit=crit, N=N_v, m=m, sd=p * np.sqrt(q * (1 - q)), tc=tc))
    V = len(vis_rows)
    if noise == "default":
        ns = NoiseSpec(rho_loc=rho_loc)
    elif noise is None:
        ns = None
    elif isinstance(noise, dict):
        ns = NoiseSpec(**{"rho_loc": rho_loc, **noise})
    else:
        ns = noise
    rushes = ((tuple([surge[0]]), surge_h[0] * 3600.0, surge_h[1] * 3600.0, surge[1])
              + ((float(surge_ramp_s),) if surge_ramp_s else ()),) if surge else ()
    spec = DemandSpec(classes=[ClassSpec(r["site"], r["N"], r["m"]) for r in vis_rows],
                      loc_types=list(site_types), beta=beta, peak_trough=peak_trough,
                      dwell=DwellLaw((q_s, 1 - q_s), (H_s, H_l)), heaviness=hv, noise=ns, rushes=rushes, dt=dt,
                      grid_s=60.0, horizon_s=max(2.0, np.ceil((duration_h + 1) / 24.0)) * 86400.0)
    C = V * KH
    vis = np.repeat(np.arange(V), KH)
    hfac = np.tile(hv.h, V)
    site = np.array([vis_rows[v]["site"] for v in vis])
    crit = np.array([vis_rows[v]["crit"] for v in vis])
    m0 = np.array([vis_rows[v]["m"] for v in vis]) * hfac
    s0 = np.array([vis_rows[v]["sd"] for v in vis]) * hfac
    tcorr = np.array([vis_rows[v]["tc"] for v in vis])
    elig = np.zeros((C, M), bool)
    for c in range(C):
        r = vis_rows[vis[c]]
        elig[c] = True if r["kind"] == "region" else ((np.abs(upf_site - r["site"]) <= 1) if r["kind"] == "neigh"
                                                      else (upf_site == r["site"]))
    S_tot = sum(r["N"] for r in vis_rows); T_tot = sum(r["N"] * r["m"] for r in vis_rows)
    t_cap = np.full(M, T_tot / (SITES_ * cap_basis) / util)
    s_cap = np.full(M, S_tot / (SITES_ * cap_basis) / util)
    if cap_factor is not None:
        f = np.asarray(cap_factor, float)[upf_site]; t_cap = t_cap * f; s_cap = s_cap * f
    cpu_v = np.ones(V)
    if cpu_spread and cpu_spread > 1.0:
        L = np.array([float(classes[i % len(classes)].get("pkt_bytes", 1000.0)) for i in range(V)])
        if L.max() > L.min():
            g = np.log(cpu_spread) / np.log(L.max() / L.min())
            raw = (L.max() / L) ** g                           # max/min = cpu_spread exactly
            wt = np.array([r["N"] * r["m"] for r in vis_rows])
            cpu_v = raw / ((wt * raw).sum() / wt.sum())
    w = World4(s_cap=s_cap, t_cap=t_cap, hard_cap=np.full(M, np.inf), elig=elig, vis=vis, site=site,
               critical=crit, hfac=hfac, m0=m0, s0=s0, tcorr=tcorr, upf_site=upf_site, spec=spec,
               duration=duration_h * 3600.0, warmup=warmup_h * 3600.0, dt=dt,
               site_slots=np.asarray(site_slots if site_slots is not None else [ups] * SITES_, int),
               w_s=float(upfoi_w[0]), w_t=float(upfoi_w[1]),
               heaviness_redraw_s=None if heaviness_redraw_h is None else 3600.0 * float(heaviness_redraw_h),
               cpu_int=cpu_v[vis])
    w.prof = DemandPlant(spec, seed=0)
    return w


def _site_max(w, s, slots):
    """Usable UPF slots at site s for a controller sized for `slots` per site."""
    return int(min(slots, w.site_slots[s])) if getattr(w, "site_slots", None) is not None else int(slots)


def elig_groups(w):
    """Eligibility groups over visible classes: list of (eligible sites, member visible classes)."""
    out = {}
    for v in range(w.V):
        c = int(np.where(w.vis == v)[0][0])
        sites = tuple(sorted(set(w.upf_site[w.elig[c]].tolist())))
        key = (sites, int(w.site[c])) if len(sites) == 1 else (sites,)
        out.setdefault(key, (sites, []))[1].append(v)
    return [(np.array(s), np.array(vs)) for s, vs in out.values()]

