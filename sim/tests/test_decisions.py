"""Decisions as data objects (upfsim.decisions): bundle-level moves, the move report, migration cost, and one
controller in both roles."""
import numpy as np
import pytest
import yaml

from upfsim import runner
from upfsim.api import Life, Placement, Planner, Reactive, SMFConfig, simulate
from upfsim.decisions import CountDecision, Decision, Move, PlacementAdvice, delta_from_moves, moves_from_delta

SHORT = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}}}
INTERNET0, XR0 = 0, 4          # bundles: locality 0's internet (any site) and XR (its own site only)


def _world(tmp_path, topology=None):
    cfg = dict(SHORT, **({"topology": topology} if topology else {}))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    _, jobs, _ = runner.prepare(tmp_path / "c.yaml")
    return runner.make_world(jobs[0])


class MoveOnce(Planner):
    """At the first measured epoch, ask for `moves`; record every report it is handed."""
    name = "move-once"

    def __init__(self, moves, at=1800.0):
        self.moves, self.at, self.reports, self.done = moves, at, [], False

    def plan(self, obs, n):
        self.reports.append((obs.t, obs.moves_report))
        if obs.t >= self.at and not self.done:
            self.done = True
            return Decision(placement=PlacementAdvice(moves=list(self.moves)))
        return None


def _run(w, planner, debug=None):
    return simulate(w, Placement(SMFConfig(), planner, planner.name), Reactive(48.0), life=Life(), seed=1, debug=debug)


def test_moves_from_delta_and_back_are_exact(tmp_path):
    w = _world(tmp_path)
    rng = np.random.default_rng(0)
    d = np.zeros((w.C, w.M), np.int64)
    for c in rng.choice(w.C, 10, replace=False):
        js = rng.choice(w.M, 4, replace=False)
        d[c, js[:2]] = -rng.integers(1, 50, 2); d[c, js[2]] = -d[c, js[:2]].sum() - 7; d[c, js[3]] = 7
    assert np.array_equal(delta_from_moves(moves_from_delta(d, w), w), d)
    with pytest.raises(ValueError):
        moves_from_delta(np.eye(w.C, w.M, dtype=np.int64), w)             # not conserved


def test_a_bundle_move_is_executed_reported_and_costed(tmp_path):
    w = _world(tmp_path)
    p = MoveOnce([Move(INTERNET0, src_site=0, dst_site=1, count=2000)])
    dbg = []
    o = _run(w, p, dbg)
    k = o.kpis()
    rep = next(r for t, r in p.reports if t > p.at)                       # handed back at the next epoch
    assert 0 < rep.executed <= 2000 and rep.requested == 2000 and rep.cross_site == rep.executed
    assert k["mig_total"]["routine"] == rep.executed and k["mig_x_total"]["routine"] == rep.executed
    assert k["mig_cost"] == pytest.approx(rep.executed)                    # default: 1 per cross-site move


def test_a_move_outside_the_bundles_eligibility_is_rejected(tmp_path):
    w = _world(tmp_path)
    p = MoveOnce([Move(XR0, src_site=0, dst_site=2, count=500)])          # XR: own site only
    k = _run(w, p).kpis()
    rep = next(r for t, r in p.reports if t > p.at)
    assert rep.requested == 500 and rep.executed == 0 and k["mig_total"]["routine"] == 0


def test_pair_specific_migration_cost(tmp_path):
    topo = {"migration": {"pairs": {"s0": {"s1": 2.5}}}}
    w = _world(tmp_path, topology=topo)
    p = MoveOnce([Move(INTERNET0, 0, 1, 1000), Move(INTERNET0, 0, 2, 1000)])
    k = _run(w, p).kpis()
    rep = next(r for t, r in p.reports if t > p.at)
    assert rep.executed > 0
    assert k["mig_cost"] > rep.executed                                    # some moves to s1 at 2.5


def test_a_heaviness_type_moves_only_that_type(tmp_path):
    w = _world(tmp_path)
    p = MoveOnce([Move(INTERNET0, 0, 1, 300, heaviness=3)])               # the heaviest 1 %
    dbg = []
    _run(w, p, dbg)
    i = next(i for i, e in enumerate(dbg) if e["t"] >= p.at)
    moved = dbg[i]["moved"] if "moved" in dbg[i] else None
    n_before, n_after = dbg[i]["n"], dbg[i + 1]["n"]
    s1 = w.upf_site == 1
    assert n_after[3, s1].sum() > n_before[3, s1].sum()                    # hidden class 3 = bundle 0, type 3
    assert moved is not None and moved.sum() == 0                          # not via the per-class (pinned) path


class Global(Planner):
    """One controller in both roles: placement (site weights) and counts."""
    name = "global"

    def __init__(self):
        self.resets = 0; self.calls = {"plan": 0, "decide": 0}

    def reset(self, w, rng, K):
        super().reset(w, rng, K); self.resets += 1

    def initial(self, w):                                                  # the count role: 4 serving per site
        return np.array([i % 16 < 4 for i in range(w.M)])

    def plan(self, obs, n):
        self.calls["plan"] += 1
        return None

    def decide(self, obs, w):
        self.calls["decide"] += 1
        sw = np.zeros((w.V, 4)); sw[:, 0] = 1.0
        for v in range(w.V):                                               # every bundle to its first eligible site
            el = np.unique(w.upf_site[w.elig[np.flatnonzero(w.bundle == v)[0]]]); sw[v] = 0; sw[v, el[0]] = 1.0
        return Decision(counts=CountDecision({s: 5 for s in range(4)}), placement=PlacementAdvice(site_weights=sw))


def test_one_controller_in_both_roles(tmp_path):
    w = _world(tmp_path)
    g = Global()
    o = simulate(w, Placement(SMFConfig(), g, "global"), g, life=Life(), seed=1)
    assert g.resets == 1 and g.calls["decide"] == 90 and g.calls["plan"] == 91   # + the initial population
    assert o.kpis()["n_scale_out"] >= 0 and o.inst_h == pytest.approx(4 * 5 * 1.0, rel=0.02)
