"""Scenario: a traffic spec, a topology, the eligibility that joins them, and the run's time span.

    traffic   upfsim.traffic.TrafficSpec    localities, session types, demand law (no sites, no UPFs)
    topo      upfsim.topology.Topology      sites, UPF slots and capacities, access latencies, migration costs
    elig      (C, M) bool                   where each hidden class may be anchored

The properties below give the parts' most used arrays under short names (w.bundle is w.traffic.bundle, w.M is
w.topo.M, ...), so decision makers and the plant can treat a Scenario as one object.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import SESS_PER_UPF, SITE_W
from . import topology as _topology
from . import traffic as _traffic
from .topology import Topology, size_capacities
from .traffic import TrafficSpec, build_traffic

@dataclass
class Scenario:
    traffic: TrafficSpec
    topo: Topology
    elig: np.ndarray                   # (C, M)
    duration: float = 30 * 3600.0      # run length (s), warm-up included
    warmup: float = 6 * 3600.0         # unmeasured warm-up (s)
    dt: float = 10.0                   # simulation step (s)
    w_s: float = 0.4                   # UpfOI weights: 100 (w_s N / s_cap + w_t T / t_cap)
    w_t: float = 0.6

    @property
    def spec(self):
        """the demand spec (profiles, lifetimes, heaviness, noise)"""
        return self.traffic.demand

    @property
    def prof(self):
        """deterministic profiles: what a calendar forecast knows"""
        return self.traffic.prof

    @property
    def bundle(self):
        """(C,) session bundle of each hidden class"""
        return self.traffic.bundle

    @property
    def locality(self):
        """(C,) origin locality of each hidden class"""
        return self.traffic.locality

    @property
    def critical(self):
        """(C,) counted in the QoS measure"""
        return self.traffic.critical

    @property
    def hfac(self):
        """(C,) heaviness multiplier"""
        return self.traffic.hfac

    @property
    def m0(self):
        """(C,) mean per-session rate at activity 1"""
        return self.traffic.m0

    @property
    def s0(self):
        """(C,) per-session ON/OFF rate sd at activity 1"""
        return self.traffic.s0

    @property
    def tcorr(self):
        """(C,) burst correlation time (s)"""
        return self.traffic.tcorr

    @property
    def cpu_int(self):
        """(C,) CPU per unit throughput"""
        return self.traffic.cpu_int

    @property
    def heaviness_redraw_s(self):
        """mean time a session keeps its heaviness type (None: life)"""
        return self.traffic.heaviness_redraw_s

    @property
    def C(self):
        """hidden classes"""
        return self.traffic.C

    @property
    def V(self):
        """session bundles"""
        return self.traffic.V

    @property
    def hold(self):
        """(C,) mean session lifetime"""
        return self.traffic.hold

    @property
    def upf_site(self):
        """(M,) site of each UPF slot"""
        return self.topo.upf_site

    @property
    def s_cap(self):
        """(M,) session capacity"""
        return self.topo.s_cap

    @property
    def t_cap(self):
        """(M,) throughput capacity"""
        return self.topo.t_cap

    @property
    def hard_cap(self):
        """(M,) session cap per UPF"""
        return self.topo.hard_cap

    @property
    def site_slots(self):
        """(S,) UPF slots per site"""
        return self.topo.site_slots

    @property
    def M(self):
        """UPF slots"""
        return self.topo.M

    def modulation(self, t):
        """Known-calendar (count factor, activity factor) per hidden class at time t (TrafficSpec.modulation)."""
        return self.traffic.modulation(t)


def eligibility(traffic, topo):
    """(C, M) bool: per hidden class, the UPF slots at the sites that may anchor it: the sites connected to its
    locality within the class's latency budget, or its home site only if the class is pinned."""
    if not traffic.C:
        return np.zeros((0, topo.M), bool)
    return np.array([topo.eligible(traffic.locality[c], traffic.max_latency[c], traffic.pinned[c])
                     for c in range(traffic.C)], bool)


def scenario_from_config(cfg) -> Scenario:
    """The Scenario of a resolved configuration: its `traffic` and `topology` sections, time span and UpfOI weights."""
    tm, uo = cfg["time"], cfg["upfoi"]
    tr = _traffic.from_config(cfg["traffic"], dt=tm["dt_s"], duration_h=tm["warmup_h"] + tm["measure_h"])
    topo = _topology.from_config(cfg["topology"], tr.locality_names, tr.n_bar, [c.r_bar for c in tr.demand.classes])
    return Scenario(traffic=tr, topo=topo, elig=eligibility(tr, topo), duration=(tm["warmup_h"] + tm["measure_h"]) * 3600.0,
                    warmup=tm["warmup_h"] * 3600.0, dt=tm["dt_s"], w_s=float(uo["w_s"]), w_t=float(uo["w_t"]))


def build_scenario(*, util=0.55, upf_per_site=8, cap_basis=4, beta=0.1, peak_trough=6.0,
                   dwell=(0.2, 1800.0, 86400.0), sigma_h=1.0, noise="default", rho_loc=0.9,
                   site_types=("business", "residential", "residential", "residential"),
                   surge=(0, 2.0), surge_h=(14.0, 16.0), surge_ramp_s=0.0, duration_h=30.0, warmup_h=6.0, dt=10.0,
                   sess_per_upf=SESS_PER_UPF, site_slots=None, cap_factor=None, classes=None, site_weights=None,
                   heaviness_probs=(0.5, 0.4, 0.09, 0.01), upfoi_w=(0.4, 0.6), heaviness_redraw_h=None,
                   cpu_spread=1.0, adjacency=None, peak_shift_h=None) -> Scenario:
    """A region from keyword arguments, for tests and scripts (a config file goes through scenario_from_config).
    Sites form a chain, one locality each, upf_per_site slots; sess_per_upf x sites x cap_basis sessions on
    average, split by site_weights; capacities sized so that `cap_basis` UPFs per site carry the mean load at
    `util`. site_slots: usable slots per site; cap_factor: per-site capacity multiplier. classes: dicts with either
    max_latency_ms / pinned or the older `eligibility` kind (region | neigh | edge | pinned). adjacency: (sites,
    sites) 0/1, [origin, host]: where region and neigh sessions may be hosted (diagonal forced to 1); None: region
    = any site, neigh = own and adjacent index. surge: (site, factor) of the rush over surge_h hours."""
    from .topology import DEFAULT_ACCESS
    from .traffic import KIND_BUDGET as KIND
    ATTACH_MS, LINK_MS = DEFAULT_ACCESS["attach_ms"], DEFAULT_ACCESS["link_ms"]
    W = np.asarray(SITE_W if site_weights is None else site_weights, float); S = len(W)
    adj = None
    if adjacency is not None:
        adj = np.asarray(adjacency).astype(bool) | np.eye(S, dtype=bool)
        if adj.shape != (S, S):
            raise ValueError(f"adjacency has shape {adj.shape} for {S} sites")
    cls = []
    for cl in (_traffic.default_classes() if classes is None else classes):
        cl = dict(cl)
        if "eligibility" in cl:
            kind = cl.pop("eligibility")
            cl["pinned"] = kind == "pinned"
            cl["max_latency_ms"] = 8 if (adj is not None and kind in ("region", "neigh")) else KIND[kind]
        cls.append(cl)
    rushes = ((tuple([surge[0]]), surge_h[0] * 3600.0, surge_h[1] * 3600.0, surge[1])
              + ((float(surge_ramp_s),) if surge_ramp_s else ()),) if surge else ()
    tr = build_traffic(total_sessions=sess_per_upf * S * cap_basis, loc_weights=W, loc_types=site_types,
                       classes=cls, beta=beta, peak_trough=peak_trough, dwell=dwell, sigma_h=sigma_h,
                       heaviness_probs=heaviness_probs, noise=noise, rho_loc=rho_loc, rushes=rushes,
                       peak_shift_h=peak_shift_h, heaviness_redraw_h=heaviness_redraw_h, cpu_spread=cpu_spread,
                       dt=dt, duration_h=duration_h)
    mean_rate = [c.r_bar for c in tr.demand.classes]
    upf_site, s_cap, t_cap = size_capacities(tr.n_bar, mean_rate, S, upf_per_site, util, cap_basis, cap_factor)
    if adj is None:                                   # a chain: latency = attach + 5 ms per hop
        hops = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
        access = ATTACH_MS + LINK_MS * hops
    else:
        access = np.where(adj, ATTACH_MS + LINK_MS * (1 - np.eye(S)), np.inf)
    topo = Topology(upf_site=upf_site, s_cap=s_cap, t_cap=t_cap, access=access,
                    site_slots=np.asarray(site_slots if site_slots is not None else [upf_per_site] * S, int))
    return Scenario(traffic=tr, topo=topo, elig=eligibility(tr, topo), duration=duration_h * 3600.0,
                    warmup=warmup_h * 3600.0, dt=dt, w_s=float(upfoi_w[0]), w_t=float(upfoi_w[1]))




def _site_max(w, s, slots):
    """Usable UPF slots at site s for a controller sized for `slots` per site."""
    return int(min(slots, w.site_slots[s])) if getattr(w, "site_slots", None) is not None else int(slots)


def elig_groups(w):
    """Eligibility groups over visible classes: list of (eligible sites, member visible classes)."""
    out = {}
    for v in range(w.V):
        c = int(np.where(w.bundle == v)[0][0])
        sites = tuple(sorted(set(w.upf_site[w.elig[c]].tolist())))
        key = (sites, int(w.locality[c])) if len(sites) == 1 else (sites,)
        out.setdefault(key, (sites, []))[1].append(v)
    return [(np.array(s), np.array(vs)) for s, vs in out.values()]
