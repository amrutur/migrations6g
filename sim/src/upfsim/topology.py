"""Topology: sites, UPF slots and capacities, which sites can serve which locality, and the cost of moving a session.

Static: a Topology knows nothing of time or randomness. It is described by a topology file (configs/topology/; sim/docs/Usage_Manual.md section 4):

    access     (L, S) data-plane latency (ms) from each locality to each site; inf = the site cannot serve it.
               Eligibility is this bipartite relation: a session may be anchored at the sites within its class's
               latency budget (a pinned class: its locality's home site only).
    mig_cost   (S, S) cost of moving a session's anchor between sites (the move and its disruption).
    links      physical links between sites. They are used only to derive `access` (attach latency + shortest
               path), which is how a physical network (e.g. a GraphML file) becomes an access table.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Topology:
    upf_site: np.ndarray               # (M,) site of each UPF slot
    s_cap: np.ndarray                  # (M,) session capacity
    t_cap: np.ndarray                  # (M,) throughput capacity
    site_slots: np.ndarray             # (S,) usable slots per site
    access: np.ndarray = None          # (L, S) data-plane latency locality -> site (ms); inf: not connected
    home: np.ndarray = None            # (L,) home site of each locality (a site may be home to several, or none)
    mig_cost: np.ndarray = None        # (S, S) cost of moving a session's anchor from site a to site b
    hard_cap: np.ndarray = None        # (M,) session cap per UPF (inf: none)
    site_names: tuple = ()

    def __post_init__(self):
        if self.hard_cap is None:
            self.hard_cap = np.full(len(self.upf_site), np.inf)
        S = int(self.upf_site.max()) + 1
        if self.home is None:
            self.home = np.arange(S)
        if self.mig_cost is None:
            self.mig_cost = 1.0 - np.eye(S)

    @property
    def M(self):
        return len(self.upf_site)

    @property
    def n_sites(self):
        return int(self.upf_site.max()) + 1

    def eligible_sites(self, locality, max_latency=np.inf, pinned=False):
        """(S,) bool: sites where a session from `locality` may be anchored. pinned: its home site only;
        otherwise the connected sites whose access latency is within max_latency (inf: any connected site)."""
        if pinned:
            return np.arange(self.n_sites) == self.home[locality]
        lat = self.access[locality]
        return np.isfinite(lat) & (lat <= max_latency + 1e-9)

    def eligible(self, locality, max_latency=np.inf, pinned=False):
        """(M,) bool: the UPF slots at the eligible sites."""
        return self.eligible_sites(locality, max_latency, pinned)[self.upf_site]


# ---- families: generated sites and links -------------------------------------------------------------------
def _named(n, slots):
    return [dict(name=f"s{i}", slots=int(slots), serves=[f"l{i}"]) for i in range(n)]


def _fam_clique(sites=4, slots=16):
    return _named(sites, slots), [[f"s{a}", f"s{b}"] for a in range(sites) for b in range(a + 1, sites)]


def _fam_chain(sites=4, slots=16):
    return _named(sites, slots), [[f"s{i}", f"s{i + 1}"] for i in range(sites - 1)]


def _fam_ring(sites=4, slots=16):
    return _named(sites, slots), [[f"s{i}", f"s{(i + 1) % sites}"] for i in range(sites if sites > 2 else sites - 1)]


def _fam_ring_of_rings(rings=2, sites_per_ring=4, slots=16):
    """`rings` local rings of `sites_per_ring` sites; the last site of each ring is its gateway, and the gateways
    form the upper ring (one link when there are two)."""
    k, m = rings, sites_per_ring; links = set()
    for r in range(k):
        for i in range(m):
            a, b = r * m + i, r * m + (i + 1) % m
            if a != b:
                links.add((min(a, b), max(a, b)))
        ga, gb = r * m + m - 1, ((r + 1) % k) * m + m - 1
        if ga != gb:
            links.add((min(ga, gb), max(ga, gb)))
    return _named(k * m, slots), [[f"s{a}", f"s{b}"] for a, b in sorted(links)]


FAMILIES = {"clique": _fam_clique, "chain": _fam_chain, "ring": _fam_ring, "ring_of_rings": _fam_ring_of_rings}

KEYS = {"family", "params", "sites", "links", "access", "migration", "capacity"}
DEFAULT_ACCESS = dict(derive="links", attach_ms=1.0, link_ms=5.0, table=None)
DEFAULT_MIGRATION = dict(within_site=0.0, cross_site=1.0, pairs=None)
DEFAULT_CAPACITY = dict(util=0.55, cap_basis=4, factor=None)


def _patch_list(items, patch, what):
    """Apply {index: {field: value}} to a list of mappings (how a file overrides single entries of a list)."""
    out = [dict(x) for x in items]
    for i, v in (patch or {}).items():
        if not (isinstance(i, int) and 0 <= i < len(out)):
            raise KeyError(f"{what}: no entry {i!r} (there are {len(out)})")
        out[i].update(v)
    return out


def resolve(sec: dict) -> dict:
    """A topology section with its family expanded and its defaults filled in: explicit sites and links."""
    unknown = set(sec) - KEYS
    if unknown:
        raise KeyError(f"topology: unknown key(s) {sorted(unknown)}")
    out = dict(sec)
    sites, links = sec.get("sites"), sec.get("links")
    if sec.get("family"):
        if sec["family"] not in FAMILIES:
            raise KeyError(f"topology: unknown family {sec['family']!r} (known: {sorted(FAMILIES)})")
        fs, fl = FAMILIES[sec["family"]](**(sec.get("params") or {}))
        sites = _patch_list(fs, sites, "topology.sites") if isinstance(sites, dict) or sites is None else sites
        links = fl if links is None else links
    if not isinstance(sites, list) or not sites:
        raise ValueError("topology: `sites` must be a list of sites (or name a `family`)")
    out["sites"] = [dict(name=st.get("name", f"s{i}"), slots=int(st["slots"]), serves=list(st.get("serves", [])))
                    for i, st in enumerate(sites)]
    out["links"] = [list(x) for x in (links or [])]
    out["access"] = {**DEFAULT_ACCESS, **(sec.get("access") or {})}
    bad = set(out["access"]) - set(DEFAULT_ACCESS)
    if bad:
        raise KeyError(f"topology.access: unknown key(s) {sorted(bad)} (an explicit table goes under `table`)")
    out["migration"] = {**DEFAULT_MIGRATION, **(sec.get("migration") or {})}
    out["capacity"] = {**DEFAULT_CAPACITY, **(sec.get("capacity") or {})}
    out.pop("family", None); out.pop("params", None)
    return out


def _shortest(n, links, index, link_ms):
    """(n, n) shortest-path latency over undirected links [a, b] or [a, b, {latency_ms}] (Floyd-Warshall)."""
    d = np.full((n, n), np.inf); np.fill_diagonal(d, 0.0)
    for ln in links:
        a, b = index[ln[0]], index[ln[1]]
        w = float(ln[2].get("latency_ms", link_ms)) if len(ln) > 2 and ln[2] else float(link_ms)
        d[a, b] = d[b, a] = min(d[a, b], w)
    for k in range(n):
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
    return d


def from_config(sec: dict, locality_names, n_bar, mean_rate) -> Topology:
    """Build a Topology from a topology section. locality_names: from the traffic section; n_bar, mean_rate:
    per visible class (the capacity sizing uses the region's mean load)."""
    t = resolve(sec)
    names = [st["name"] for st in t["sites"]]; S = len(names); L = len(locality_names)
    if len(set(names)) != S:
        raise ValueError("topology: site names must be unique")
    sidx = {n: i for i, n in enumerate(names)}; lidx = {n: i for i, n in enumerate(locality_names)}
    home = np.full(L, -1)
    for i, st in enumerate(t["sites"]):
        for loc in st["serves"]:
            li = loc if isinstance(loc, int) else lidx.get(loc)
            if li is None or not 0 <= li < L:
                raise KeyError(f"topology: site {names[i]} serves unknown locality {loc!r}")
            if home[li] >= 0:
                raise ValueError(f"topology: locality {locality_names[li]} is served by two sites")
            home[li] = i
    if (home < 0).any():
        raise ValueError(f"topology: no site serves {[locality_names[i] for i in np.flatnonzero(home < 0)]}")
    acc = t["access"]
    if acc["table"] is not None:                      # explicit: a pair not listed is not connected
        access = np.full((L, S), np.inf)
        for loc, row in acc["table"].items():
            for site, ms in row.items():
                access[lidx[loc], sidx[site]] = float(ms)
    else:
        if acc["derive"] != "links":
            raise ValueError(f"topology.access.derive: {acc['derive']!r} (only 'links', or give a `table`)")
        d = _shortest(S, t["links"], sidx, acc["link_ms"])
        access = float(acc["attach_ms"]) + d[home]
    mg = t["migration"]
    mig = np.full((S, S), float(mg["cross_site"])); np.fill_diagonal(mig, float(mg["within_site"]))
    for a, row in (mg.get("pairs") or {}).items():
        for b, v in row.items():
            mig[sidx[a], sidx[b]] = float(v)
    slots = np.array([st["slots"] for st in t["sites"]], int)
    cap = t["capacity"]
    upf_site, s_cap, t_cap = size_capacities(n_bar, mean_rate, S, slots, cap["util"], cap["cap_basis"], cap["factor"])
    return Topology(upf_site=upf_site, s_cap=s_cap, t_cap=t_cap, site_slots=slots, access=access, home=home,
                    mig_cost=mig, site_names=tuple(names))


# ---- import: GraphML (e.g. the Internet Topology Zoo) ------------------------------------------------------
def from_graphml(path, slots=16, ms_per_km=0.005, min_link_ms=0.1) -> dict:
    """A topology section from a GraphML file: one site per node, one link per edge. A link's latency is its
    `latency_ms` attribute if it has one, else the great-circle distance between its end nodes' Latitude /
    Longitude at ms_per_km (0.005 = light in fibre), else omitted (the access section's link_ms then applies).
    Site i serves locality l<i>. Write the result with yaml.safe_dump to keep it under version control."""
    import math
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    ns = root.tag[:root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    keys = {k.get("id"): (k.get("attr.name") or k.get("id")) for k in root.iter(f"{ns}key")}
    g = root.find(f"{ns}graph")
    if g is None:
        raise ValueError(f"{path}: no <graph>")

    def data(el):
        return {keys.get(d.get("key"), d.get("key")): (d.text or "").strip() for d in el.findall(f"{ns}data")}

    nodes, used = {}, set()
    for i, n in enumerate(g.findall(f"{ns}node")):
        d = data(n)
        nm = "".join(ch if ch.isalnum() else "_" for ch in (d.get("label") or n.get("id"))) or f"s{i}"
        while nm in used:
            nm += "_"
        used.add(nm)
        pos = None
        try:
            pos = (float(d["Latitude"]), float(d["Longitude"]))
        except (KeyError, ValueError):
            pass
        nodes[n.get("id")] = (nm, pos)
    sites = [dict(name=nm, slots=int(slots), serves=[f"l{i}"]) for i, (nm, _) in enumerate(nodes.values())]
    links, seen = [], set()
    for e in g.findall(f"{ns}edge"):
        a, b = e.get("source"), e.get("target")
        if a == b or a not in nodes or b not in nodes or frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        d = data(e); ms = None
        if d.get("latency_ms"):
            ms = float(d["latency_ms"])
        elif nodes[a][1] and nodes[b][1]:
            (la1, lo1), (la2, lo2) = nodes[a][1], nodes[b][1]
            h = math.sin(math.radians(la2 - la1) / 2) ** 2 + math.cos(math.radians(la1)) * math.cos(math.radians(la2)) \
                * math.sin(math.radians(lo2 - lo1) / 2) ** 2
            ms = max(min_link_ms, round(2 * 6371.0 * math.asin(math.sqrt(h)) * ms_per_km, 3))
        links.append([nodes[a][0], nodes[b][0]] + ([{"latency_ms": ms}] if ms is not None else []))
    return dict(sites=sites, links=links, access=dict(DEFAULT_ACCESS), migration=dict(DEFAULT_MIGRATION),
                capacity=dict(DEFAULT_CAPACITY))


def size_capacities(n_bar, mean_rate, n_sites, upf_per_site, util=0.55, cap_basis=4, cap_factor=None):
    """Per-UPF session and throughput capacity, sized so that `cap_basis` UPFs per site would carry the region's
    mean load at utilisation `util`. n_bar, mean_rate: per bundle. upf_per_site: UPF slots per site (one number for
    all, or one per site). cap_factor: per-site multiplier (a mixed fleet), homogeneous within a site.
    Returns (upf_site, s_cap, t_cap)."""
    upf_site = np.repeat(np.arange(n_sites), upf_per_site)
    M = len(upf_site)
    S_tot = sum(n_bar); T_tot = sum(N * m for N, m in zip(n_bar, mean_rate))
    t_cap = np.full(M, T_tot / (n_sites * cap_basis) / util)
    s_cap = np.full(M, S_tot / (n_sites * cap_basis) / util)
    if cap_factor is not None:
        f = np.asarray(cap_factor, float)[upf_site]; t_cap = t_cap * f; s_cap = s_cap * f
    return upf_site, s_cap, t_cap
