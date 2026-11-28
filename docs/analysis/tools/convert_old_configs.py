"""Convert upfsim configs from the old `world:` / `rush:` keys to the traffic and topology sections (refactor
stage 5a). Kept as a record of how the paper's configs were converted; the old keys are no longer accepted.

    python docs/analysis/tools/convert_old_configs.py FILE.yaml ...       # rewrite in place

Single values become patches on the default traffic and topology files (e.g. world.site_slots [8, 16, 16, 16] ->
topology.sites.0.slots 8); a config that changes the number of sites, their weights, types, adjacency or peak
shifts gets full sections. Sweeps over old keys are renamed (world.dwell, which the paper sweeps only in its
short-branch share, -> traffic.lifetime.short_share).
"""
from __future__ import annotations

import copy
import sys

import yaml

DEFAULT_SLOTS = 16
DEFAULT_DWELL = (0.2, 1800.0, 86400.0)
SCALAR = {"world.cpu_spread": "traffic.cpu_spread", "world.beta": "traffic.profile.beta",
          "world.heaviness_redraw_h": "traffic.heaviness.redraw_h", "world.cap_factor": "topology.capacity.factor",
          "rush.window_h": "traffic.events.0.window_h", "rush.ramp_min": "traffic.events.0.ramp_min"}
FULL = {"slots_per_site", "site_weights", "site_types", "adjacency", "peak_shift_h", "classes", "noise", "util",
        "cap_basis", "sess_per_upf", "sigma_h", "heaviness_probs", "peak_trough"}


# ---- the old translator ----
OLD_DEFAULTS = yaml.safe_load(r'''
world:
  slots_per_site: 16        # UPF slots per site (pool size)
  site_slots: null          # usable slots per site, e.g. [8, 16, 16, 16] (capped edge site); null = all
  cap_factor: null          # per-site UPF capacity multiplier, e.g. [1, 2, 1, 1] (mixed-capacity fleet)
  util: 0.55                # capacity sized so cap_basis UPFs per site carry the mean load at this utilisation
  cap_basis: 4
  sess_per_upf: 50000       # sessions per UPF at mean load
  beta: 0.1                 # share of the daily log-swing in the session count (rest in per-session rate)
  peak_trough: 6.0          # daily peak-to-trough ratio
  dwell: [0.2, 1800.0, 86400.0]   # short-lifetime share of arrivals, short mean (s), long mean (s)
  sigma_h: 1.0              # per-session heaviness, lognormal sigma
  heaviness_probs: [0.5, 0.4, 0.09, 0.01]   # heaviness types: share of sessions per bin (type = bin mean)
  heaviness_redraw_h: null  # mean time a session keeps its heaviness type (h); null = for life [ASSUMED]
  noise:                    # log-activity noise: persistent + fast OU, common + per-locality parts
    tau_slow_s: 45525.0     #   persistent time constant (12.6 h; fitted to the Milan data)
    sd_slow: 0.1162         #   persistent sd (log scale; fitted)
    tau_fast_s: 60.0
    sd_fast: 0.0065
    rho_loc: 0.9            #   correlation between localities
  site_types: [business, residential, residential, residential]   # daily-profile template per site
  site_weights: [1.4, 1.0, 0.9, 0.7]   # relative demand per site (its length = number of sites)
  adjacency: null           # sites x sites 0/1 matrix: where region and neigh sessions of each origin may be hosted
                            # (a site topology with a latency budget); null = region any site, neigh adjacent index
  peak_shift_h: null        # per-site shift of the daily profile (h); null = none
  # Session classes (one per site each). mean: mean per-session rate (units of the internet class); on_frac:
  # on/off burst duty cycle (per-session sd = mean / on_frac * sqrt(on_frac (1 - on_frac))); corr_s: burst
  # correlation time; eligibility: region (any site) | neigh (own and adjacent sites) | edge / pinned (own site);
  # critical: counted in the QoS measure; pkt_bytes: typical packet size (sets CPU per byte when cpu_spread > 1).
  # Burst parameters and packet sizes are ASSUMED (3GPP traffic-model style), and swept.
  classes:
    - {name: internet,   share: 0.50, mean: 1.0,  on_frac: 0.15, corr_s: 15.0, eligibility: region, critical: false, pkt_bytes: 900}
    - {name: iot,        share: 0.15, mean: 0.05, on_frac: 0.05, corr_s: 30.0, eligibility: region, critical: false, pkt_bytes: 120}
    - {name: short,      share: 0.15, mean: 1.0,  on_frac: 0.50, corr_s: 10.0, eligibility: region, critical: false, pkt_bytes: 700}
    - {name: voice,      share: 0.05, mean: 0.1,  on_frac: 0.40, corr_s: 2.0,  eligibility: neigh,  critical: true,  pkt_bytes: 120}
    - {name: xr,         share: 0.10, mean: 6.0,  on_frac: 0.90, corr_s: 1.0,  eligibility: edge,   critical: true,  pkt_bytes: 1200}
    - {name: enterprise, share: 0.05, mean: 2.0,  on_frac: 0.10, corr_s: 60.0, eligibility: pinned, critical: false, pkt_bytes: 800}
  # CPU per unit throughput differs by class (packet size): ratio of the most to the least intensive class.
  # 1 = one intensity (v4); bound 1500/64 ~ 23 (full-size vs minimum packets; cellular link MTU 1358 per TS 23.501
  # Annex J). Load reports carry the true (CPU-weighted) load; planners convert usage reports with the profiled
  # average (information.mode report), so a UPF's class mix makes its real load differ from the planner's estimate.
  cpu_spread: 1.0
rush:
  site_factor: [0, 2.0]     # [site, multiplier] of the unannounced rush
  window_h: [38.0, 40.0]    # rush start and end (h from the start of the run)
  ramp_min: 0.0             # linear rise before / fall after the window (min); 0 = step
''')

ATTACH_MS, LINK_MS = 1.0, 5.0        # as configs/topology/four_sites.yaml
KIND = {"region": None, "neigh": 8, "edge": 2, "pinned": None}     # max_latency_ms per old eligibility kind


def old_to_new(world: dict, rush: dict):
    """(traffic section, topology section) equivalent to the old `world` and `rush` sections."""
    S = len(world["site_weights"])
    shift = world.get("peak_shift_h") or [0] * S
    adj = world.get("adjacency")
    classes = []
    for cl in world["classes"]:
        c = {k: v for k, v in cl.items() if k != "eligibility"}
        kind = cl["eligibility"]
        c["pinned"] = kind == "pinned"
        # with an adjacency matrix, region and neigh sessions use exactly the adjacent sites
        c["max_latency_ms"] = 8 if (adj is not None and kind in ("region", "neigh")) else KIND[kind]
        classes.append(c)
    dw = world["dwell"]
    traffic = dict(
        total_sessions=world["sess_per_upf"] * S * world["cap_basis"],
        localities=[dict(name=f"l{i}", type=world["site_types"][i], weight=world["site_weights"][i],
                         peak_shift_h=shift[i]) for i in range(S)],
        session_types=classes,
        profile=dict(peak_trough=world["peak_trough"], beta=world["beta"]),
        lifetime=dict(short_share=dw[0], short_mean_s=dw[1], long_mean_s=dw[2]),
        heaviness=dict(sigma=world["sigma_h"], probs=list(world["heaviness_probs"]), redraw_h=world["heaviness_redraw_h"]),
        noise=copy.deepcopy(world["noise"]), cpu_spread=world["cpu_spread"],
        events=[dict(locality=f"l{rush['site_factor'][0]}", factor=rush["site_factor"][1],
                     window_h=list(rush["window_h"]), ramp_min=rush["ramp_min"])] if rush.get("site_factor") else [])
    slots = world["site_slots"] or [world["slots_per_site"]] * S
    topo = dict(
        sites=[dict(name=f"s{i}", slots=int(slots[i]), serves=[f"l{i}"]) for i in range(S)],
        migration=dict(within_site=0.0, cross_site=1.0, pairs=None),
        capacity=dict(util=world["util"], cap_basis=world["cap_basis"], factor=world["cap_factor"]))
    if adj is None:                                   # region: any site; neigh: own and adjacent index (a chain)
        topo["links"] = [[f"s{i}", f"s{i + 1}"] for i in range(S - 1)]
        topo["access"] = dict(derive="links", attach_ms=ATTACH_MS, link_ms=LINK_MS, table=None)
    else:
        topo["links"] = []
        topo["access"] = dict(derive=None, attach_ms=ATTACH_MS, link_ms=LINK_MS, table={
            f"l{i}": {f"s{j}": (ATTACH_MS if i == j else ATTACH_MS + LINK_MS)
                      for j in range(S) if (i == j or adj[i][j])} for i in range(S)})
    return traffic, topo


def _set(d, path, value):
    parts = [int(p) if p.isdigit() else p for p in path.split(".")]
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def _dwell_patch(dw):
    keys = ("short_share", "short_mean_s", "long_mean_s")
    return {k: float(v) for k, v, d0 in zip(keys, dw, DEFAULT_DWELL) if float(v) != d0}


def convert(d: dict) -> dict:
    """The config d with old keys replaced (a new dict, keys in their original order)."""
    world, rush = d.get("world") or {}, d.get("rush") or {}
    sweep = d.get("sweep") or {}
    if not world and not rush and not any(k.split(".")[0] in ("world", "rush") for k in sweep):
        return d
    new = {}
    for k, v in d.items():
        if k in ("world", "rush"):
            if "_placed" not in new:
                new["_placed"] = True
            continue
        new[k] = copy.deepcopy(v)
    extra = {}
    if set(world) & FULL:                               # another region: full sections, as the old translator made
        w = {**OLD_DEFAULTS["world"], **world}; r = {**OLD_DEFAULTS["rush"], **rush}
        tr, tp = old_to_new(w, r)
        extra["traffic"], extra["topology"] = tr, tp
    else:
        for k, v in world.items():
            if k == "site_slots":
                if v is not None:
                    for i, x in enumerate(v):
                        if int(x) != DEFAULT_SLOTS:
                            _set(extra, f"topology.sites.{i}.slots", int(x))
            elif k == "dwell":
                for kk, vv in _dwell_patch(v).items():
                    _set(extra, f"traffic.lifetime.{kk}", vv)
            elif f"world.{k}" in SCALAR:
                _set(extra, SCALAR[f"world.{k}"], v)
            else:
                raise KeyError(f"no conversion for world.{k}")
        for k, v in rush.items():
            if k == "site_factor":
                _set(extra, "traffic.events.0.locality", f"l{v[0]}"); _set(extra, "traffic.events.0.factor", v[1])
            elif f"rush.{k}" in SCALAR:
                _set(extra, SCALAR[f"rush.{k}"], v)
            else:
                raise KeyError(f"no conversion for rush.{k}")
    if "sweep" in new:
        sw = {}
        for k, v in new["sweep"].items():
            if k == "world.dwell":
                if any(tuple(x[1:]) != DEFAULT_DWELL[1:] for x in v):
                    raise ValueError("world.dwell sweep varies more than the short share")
                sw["traffic.lifetime.short_share"] = [float(x[0]) for x in v]
            elif k in SCALAR:
                sw[SCALAR[k]] = v
            elif k.split(".")[0] in ("world", "rush"):
                raise KeyError(f"no conversion for sweep key {k}")
            else:
                sw[k] = v
        new["sweep"] = sw
    out = {}
    for k, v in new.items():                            # traffic / topology where world / rush were
        if k == "_placed":
            for s in ("traffic", "topology"):
                if s in extra:
                    out[s] = extra[s]
        else:
            out[k] = v
    return out


def convert_file(path):
    text = open(path).read()
    head = "".join(l + "\n" for l in text.split("\n") if l.startswith("#") and text.startswith(l)) if text.startswith("#") else ""
    lines = text.split("\n"); head = []
    for l in lines:
        if l.startswith("#"):
            head.append(l)
        else:
            break
    d = yaml.safe_load(text) or {}
    c = convert(d)
    if c is d:
        return False
    with open(path, "w") as fh:
        fh.write("".join(h + "\n" for h in head))
        yaml.safe_dump(c, fh, sort_keys=False, default_flow_style=None, width=120)
    return True


if __name__ == "__main__":
    n = sum(convert_file(p) for p in sys.argv[1:])
    print(f"converted {n} of {len(sys.argv) - 1} files")
