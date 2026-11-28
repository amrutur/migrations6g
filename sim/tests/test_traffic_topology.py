"""Traffic and topology files (configs/traffic, configs/topology): loading, eligibility, families, import."""
import numpy as np
import pytest
import yaml

from upfsim import config as C
from upfsim import runner
from upfsim import topology as T


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data))
    return p


def _scn(tmp_path, data=None, overrides=None):
    return runner.make_world(C.load(_write(tmp_path, "c.yaml", data or {}), overrides))


def test_default_eligibility_by_latency_budget(tmp_path):
    """On the default chain (1 ms attach, 5 ms per link): internet anywhere, voice within one hop (6 ms <= 8),
    XR at its home site (budget 2 ms), enterprise pinned to its home site."""
    w = _scn(tmp_path)
    sites = lambda loc, typ: sorted(set(w.upf_site[w.elig[(loc * 6 + typ) * 4]].tolist()))
    assert sites(0, 0) == [0, 1, 2, 3] and sites(0, 3) == [0, 1] and sites(2, 3) == [1, 2, 3]
    assert sites(1, 4) == [1] and sites(3, 5) == [3]
    assert np.allclose(w.topo.access[0], [1, 6, 11, 16]) and np.array_equal(w.topo.home, [0, 1, 2, 3])
    assert np.array_equal(w.topo.mig_cost, 1 - np.eye(4))


def test_old_world_and_rush_keys_are_refused_with_a_pointer(tmp_path):
    for data in ({"world": {"beta": 0.2}}, {"rush": {"window_h": [1, 2]}}, {"sweep": {"world.beta": [0.2]}}):
        with pytest.raises(KeyError, match="convert_old_configs"):
            C.load(_write(tmp_path, "old.yaml", data))


def test_a_file_reference_replaces_the_section_and_an_index_path_sweeps_it(tmp_path):
    cfg = C.load(_write(tmp_path, "s.yaml", {"topology": "topology/capped_edge.yaml", "seeds": [1],
                                             "sweep": {"target": [48], "topology.sites.0.slots": [6, 8]}}))
    jobs = C.expand(cfg)
    assert [j["topology"]["sites"][0]["slots"] for j in jobs] == [6, 8]
    assert [runner.make_world(j).site_slots.tolist() for j in jobs] == [[6, 16, 16, 16], [8, 16, 16, 16]]
    assert [runner.pool_slots(j) for j in jobs] == [16, 16] and [runner.make_world(j).M for j in jobs] == [54, 56]
    assert jobs[0]["job"]["topology.sites.0.slots"] == 6


def test_a_topology_file_next_to_the_config_is_found_first(tmp_path):
    _write(tmp_path, "mine.yaml", {"base": str(C._packaged() / "topology" / "four_sites.yaml"),
                                    "sites": {3: {"slots": 4}}})
    w = _scn(tmp_path, {"topology": "mine.yaml"})
    assert w.site_slots.tolist() == [16, 16, 16, 4]


def test_explicit_access_table_and_migration_pairs(tmp_path):
    topo = {"sites": [{"name": f"s{i}", "slots": 4, "serves": [f"l{i}"]} for i in range(4)],
            "access": {"table": {"l0": {"s0": 1, "s2": 3}, "l1": {"s1": 1}, "l2": {"s2": 1, "s0": 9}, "l3": {"s3": 1}}},
            "migration": {"cross_site": 2.0, "pairs": {"s0": {"s2": 0.5}}}}
    w = _scn(tmp_path, {"topology": topo})
    sites = lambda loc, typ: sorted(set(w.upf_site[w.elig[(loc * 6 + typ) * 4]].tolist()))
    assert sites(0, 0) == [0, 2] and sites(1, 0) == [1]        # internet: every connected site
    assert sites(0, 3) == [0, 2] and sites(2, 3) == [2]        # voice, budget 8 ms: s0 is 9 ms from l2
    assert sites(0, 4) == [0]                                  # XR, budget 2 ms
    assert w.topo.mig_cost[0, 2] == 0.5 and w.topo.mig_cost[2, 0] == 2.0 and w.topo.mig_cost[1, 1] == 0.0


@pytest.mark.parametrize("family,params,n,links", [("clique", {"sites": 4}, 4, 6), ("chain", {"sites": 5}, 5, 4),
                                                   ("ring", {"sites": 5}, 5, 5),
                                                   ("ring_of_rings", {"rings": 3, "sites_per_ring": 4}, 12, 15)])
def test_families(family, params, n, links):
    t = T.resolve({"family": family, "params": params})
    assert len(t["sites"]) == n and len(t["links"]) == links
    assert [s["serves"] for s in t["sites"]] == [[f"l{i}"] for i in range(n)]


def test_ring_of_rings_two_hop_reach():
    t = T.resolve({"family": "ring_of_rings", "params": {"rings": 2, "sites_per_ring": 4}})
    d = T._shortest(8, t["links"], {f"s{i}": i for i in range(8)}, 5.0)
    assert d[0, 1] == 5 and d[0, 2] == 10 and d[3, 7] == 5 and d[0, 7] == 10 and d[0, 4] == 15 and d[1, 5] == 25


def test_a_locality_needs_exactly_one_home_site(tmp_path):
    bad = {"sites": [{"name": f"s{i}", "slots": 4, "serves": ["l0"]} for i in range(4)]}
    with pytest.raises(ValueError):
        _scn(tmp_path, {"topology": bad})


HUB = {"sites": [{"name": f"s{i}", "slots": 6, "serves": [f"l{i}"]} for i in range(4)] + [{"name": "hub", "slots": 16, "serves": []}],
       "links": [["s0", "hub"], ["s1", "hub"], ["s2", "hub"], ["s3", "hub"]]}
SHARED = {"sites": [{"name": "west", "slots": 16, "serves": ["l0", "l1"]}, {"name": "east", "slots": 16, "serves": ["l2", "l3"]}],
          "links": [["west", "east"]]}


def test_hub_and_shared_sites_eligibility(tmp_path):
    """A hub is home to no locality; a shared site is home to two. Star: 1 ms to the home site, 6 to the hub, 11 on."""
    w = _scn(tmp_path, {"topology": HUB})
    sites = lambda w, loc, typ: sorted(set(w.upf_site[w.elig[(loc * 6 + typ) * 4]].tolist()))
    assert w.topo.n_sites == 5 and w.topo.home.tolist() == [0, 1, 2, 3] and w.M == 4 * 6 + 16    # own slots per site
    assert sites(w, 0, 0) == [0, 1, 2, 3, 4] and sites(w, 0, 3) == [0, 4] and sites(w, 2, 4) == [2] and sites(w, 1, 5) == [1]
    w = _scn(tmp_path, {"topology": SHARED})
    assert w.topo.home.tolist() == [0, 0, 1, 1] and w.M == 32
    assert sites(w, 1, 4) == [0] and sites(w, 2, 5) == [1] and sites(w, 1, 3) == [0, 1] and sites(w, 3, 0) == [0, 1]


@pytest.mark.parametrize("topo", [HUB, SHARED], ids=["hub", "shared"])
@pytest.mark.parametrize("policy,ctrl", [("jsq-rate300", "reactive"), ("greedyz@1e-3", "mpc-dist"), ("jsq", "joint-mpc"),
                                          ("twotier", "mpc-even")])
def test_hub_and_shared_sites_run(tmp_path, topo, policy, ctrl):
    """Every policy family runs where sites and localities are not one to one; the hub carries sessions."""
    cfg = {"topology": topo, "seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "controllers": {"model": "cal"},
           "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}},
           "sweep": {"policy": [policy], "controller": [ctrl], "target": [48]}}
    _, jobs, _ = runner.prepare(_write(tmp_path, "c.yaml", cfg))
    row = runner.run_job(jobs[0])
    assert "error" not in row, row.get("tb")
    assert row["inst_h"] > 0 and 0 < row["p99"] < 200


GRAPHML = """<?xml version="1.0" encoding="utf-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key attr.name="label" attr.type="string" for="node" id="d0"/>
  <key attr.name="Latitude" attr.type="double" for="node" id="d1"/>
  <key attr.name="Longitude" attr.type="double" for="node" id="d2"/>
  <key attr.name="latency_ms" attr.type="double" for="edge" id="d3"/>
  <graph edgedefault="undirected">
    <node id="0"><data key="d0">Bengaluru</data><data key="d1">12.97</data><data key="d2">77.59</data></node>
    <node id="1"><data key="d0">Chennai</data><data key="d1">13.08</data><data key="d2">80.27</data></node>
    <node id="2"><data key="d0">Hyderabad</data><data key="d1">17.39</data><data key="d2">78.49</data></node>
    <node id="3"><data key="d0">Mumbai</data></node>
    <edge source="0" target="1"/>
    <edge source="1" target="2"/>
    <edge source="1" target="0"/>
    <edge source="2" target="3"><data key="d3">4.5</data></edge>
  </graph>
</graphml>
"""


def test_graphml_import(tmp_path):
    f = tmp_path / "net.graphml"; f.write_text(GRAPHML)
    t = T.from_graphml(f, slots=8)
    assert [s["name"] for s in t["sites"]] == ["Bengaluru", "Chennai", "Hyderabad", "Mumbai"]
    assert len(t["links"]) == 3                                   # the duplicate edge is dropped
    by = {(a, b): (x[0] if x else None) for a, b, *x in t["links"]}
    assert by[("Bengaluru", "Chennai")]["latency_ms"] == pytest.approx(290.2 * 0.005, rel=0.02)   # ~290 km of fibre
    assert by[("Hyderabad", "Mumbai")] == {"latency_ms": 4.5}
    (tmp_path / "net.yaml").write_text(yaml.safe_dump(t))        # a native file, usable as a topology
    w = _scn(tmp_path, {"topology": "net.yaml"})
    assert w.M == 32 and w.topo.site_names[3] == "Mumbai"
    assert w.topo.access[0, 1] == pytest.approx(1.0 + by[("Bengaluru", "Chennai")]["latency_ms"])
    assert np.isfinite(w.topo.access).all()
