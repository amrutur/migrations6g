"""Scripted decisions (upfsim.scripted): a recorded controller replays exactly; plans load from configs."""
import numpy as np
import pytest
import yaml

from upfsim import runner
from upfsim.api import JSQ, HPA, Life, Reactive, build_scenario, simulate
from upfsim.scripted import Plan, Recording, Scripted


@pytest.fixture(scope="module")
def world():
    return build_scenario(duration_h=4.0, warmup_h=1.0, upf_per_site=8, surge=(0, 2.5), surge_h=(2.0, 3.0))


def _row(o):
    k = o.kpis(); k.pop("wall"); k.pop("ctrl")
    return k


@pytest.mark.parametrize("ctrl", [lambda: Reactive(48.0), lambda: HPA(48.0)], ids=["reactive", "hpa"])
def test_replaying_a_recorded_controller_reproduces_its_run(world, ctrl, tmp_path):
    rec = Recording(ctrl())
    a = _row(simulate(world, JSQ(), rec, life=Life(), seed=2))
    plan = rec.plan(world, meta={"note": "test"})
    assert plan.counts.shape == (240, 4) and (plan.counts >= 1).all()
    plan.save(tmp_path / "p.npz")
    b = _row(simulate(world, JSQ(), Scripted(Plan.load(tmp_path / "p.npz")), life=Life(), seed=2))
    assert a == b


def test_a_plan_for_another_topology_is_refused(world):
    plan = Plan(60.0, np.full((10, 3), 4), np.ones(24, bool))
    with pytest.raises(ValueError):
        simulate(world, JSQ(), Scripted(plan), life=Life(), seed=1)


def test_scripted_controller_and_site_shares_from_a_config(tmp_path):
    """controllers.scripted_plan names the file; policy `scripted` advises its site shares. Shares that send every
    movable bundle's new sessions to site 1 put most region sessions there."""
    base = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}},
            "sweep": {"policy": ["jsq"], "controller": ["reactive"], "target": [48]}}
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(base))
    _, jobs, _ = runner.prepare(tmp_path / "a.yaml")
    w = runner.make_world(jobs[0])
    E, S, V = 91, 4, w.V
    shares = np.zeros((E, V, S))
    for v in range(V):
        el = np.unique(w.upf_site[w.elig[np.flatnonzero(w.bundle == v)[0]]])
        shares[:, v, 1 if 1 in el else el[0]] = 1.0
    Plan(60.0, np.full((E, S), 6), np.array([i % 16 < 6 for i in range(w.M)]), shares).save(tmp_path / "p.npz")
    cfg = dict(base, controllers={"scripted_plan": "p.npz"}, sweep=dict(base["sweep"], policy=["scripted"], controller=["scripted"]))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(cfg))
    _, jobs, _ = runner.prepare(tmp_path / "b.yaml")
    row = runner.run_job(jobs[0])
    assert "error" not in row, row.get("tb")
    assert row["n_scale_out"] == 0 and row["inst_h"] == pytest.approx(4 * 6 * 1.0)   # 6 serving per site, as planned
    dbg = []
    from upfsim.api import Placement, SMFConfig
    from upfsim.scripted import ScriptedPlacement
    pl = Plan.load(tmp_path / "p.npz")
    simulate(w, Placement(SMFConfig(), ScriptedPlacement(pl), "s"), Scripted(pl), life=Life(), seed=1, debug=dbg)
    n = dbg[-1]["n"]; region = np.isin(w.bundle % 6, [0, 1, 2])          # internet, iot, short: any site
    per_site = np.array([n[region][:, w.upf_site == s].sum() for s in range(S)])
    assert per_site[1] > 0.5 * per_site.sum()


def test_recording_refuses_an_adviser():
    from upfsim.joint_mpc import JointMPC
    with pytest.raises(TypeError):
        Recording(JointMPC(48.0))


def test_oracle_plan_replays_in_the_simulator(tmp_path):
    """An oracle solution becomes a plan (counts rounded up, site shares from its inflows) that the simulator
    replays: the counts are applied and the run's instance-hours are at least the oracle's continuous bound."""
    from upfsim.analysis import oracle as O
    from upfsim.api import Placement, SMFConfig
    from upfsim.scripted import ScriptedPlacement
    cfg = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}},
           "topology": "topology/capped_edge.yaml"}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    d = O.extract(str(tmp_path / "c.yaml"), 1)
    sol = O.solve(d, tau=60.0, moves=False, solver="ipm", keep=True)
    assert sol["status"] == "Optimal"
    plan = O.to_plan(d, sol)
    assert plan.counts.shape == (d["K"], 4) and np.allclose(plan.site_shares.sum(2), 1.0) and (plan.site_shares >= -1e-9).all()
    _, jobs, _ = runner.prepare(tmp_path / "c.yaml")
    w = runner.make_world(jobs[0])
    o = simulate(w, Placement(SMFConfig(), ScriptedPlacement(plan), "oracle"), Scripted(plan), life=Life(), seed=1,
                  source=runner.make_source(jobs[0], 1))
    assert o.inst_h >= sol["inst_h"] - 1e-6


def test_oracle_integer_schedule_and_fixed_count_peak(tmp_path):
    """O-INT: the integer counts carry the planned load at the solution's level, close at most one UPF per epoch,
    change no more often than plain rounding, and the lowest peak with them fixed is at most the LP placement's."""
    from upfsim.analysis import oracle as O
    cfg = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}},
           "topology": "topology/capped_edge.yaml"}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    d = O.extract(str(tmp_path / "c.yaml"), 1)
    sol = O.solve(d, tau=56.0, moves=False, solver="ipm", keep=True)
    n = O.integer_schedule(d, sol)
    Q = O.site_load(d, sol); lb = np.clip(np.ceil(Q / 56.0 - 1e-6), 1, d["slots"][None, :])
    assert (n >= lb).all() and (np.diff(n, axis=0) >= -1).all()
    assert (np.diff(n, axis=0) != 0).sum() <= (np.diff(lb, axis=0) != 0).sum()
    fx = O.solve(d, floor=True, moves=False, solver="ipm", keep=True, counts=n)
    km = d["k_meas"]
    assert fx["status"] == "Optimal" and fx["floor"] <= (Q[km:] / n[km:]).max() + 1e-6
    plan = O.to_plan(d, fx, counts=n, target=fx["floor"])
    assert plan.meta["target"] == fx["floor"] and (plan.counts >= n).all()          # asked a spin-up ahead
    assert Scripted(plan).target == fx["floor"]


def test_oracle_replay_follows_its_plan(tmp_path):
    """A plan with per-class splits, replayed with the lifecycle it assumes (evacuation inside the site, spread by
    headroom below the plan's level), keeps each site's sessions at the planned numbers, and the load the oracle
    predicts for it (the plant's formula with the seed's burst noise) is the load the run measures."""
    from upfsim.analysis import oracle as O
    from upfsim.api import Placement, SMFConfig
    from upfsim.scripted import ScriptedPlacement
    cfg = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}},
           "topology": "topology/capped_edge.yaml"}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    d = O.extract(str(tmp_path / "c.yaml"), 1)
    sol = O.solve(d, tau=60.0, moves=False, solver="ipm", keep=True)
    n = O.integer_schedule(d, sol)
    plan = O.to_plan(d, sol, counts=n, target=60.0)
    C, B = d["Ncb"].shape[1:]
    assert plan.class_shares.shape == (d["K"], C, B, 4) and np.allclose(plan.class_shares.sum(3), 1.0, atol=1e-5)
    plan.save(tmp_path / "p.npz"); plan = Plan.load(tmp_path / "p.npz")
    assert plan.class_shares is not None and O.to_plan(d, sol, counts=n, by_class=False).class_shares is None
    # the predicted load: per step and site, never below the plan's mean load per UPF by more than the bursts
    pred = O.predict(d, sol, n); km, spe = d["k_meas"], d["spe"]
    assert pred.shape == (d["K"] * spe, 4)
    margin, _ = O.burst_margin(d, sol, n)
    assert np.allclose(pred.reshape(d["K"], spe, 4).max(1), O.site_load(d, sol) / n + margin)
    assert abs(margin[km:]).max() < 10.0                              # bursts and the 10 s steps: a few points
    _, jobs, _ = runner.prepare(tmp_path / "c.yaml")
    w = runner.make_world(jobs[0]); dbg = []
    o = simulate(w, Placement(SMFConfig(), ScriptedPlacement(plan), "oracle"), Scripted(plan),
                 life=Life(evac_scope="site_only", target=60.0), seed=1, source=runner.make_source(jobs[0], 1), debug=dbg)
    got = np.array([dbg[-1]["n"][:, w.upf_site == s].sum() for s in range(4)])
    assert np.allclose(got, O.site_sessions(d, sol)[-1], rtol=0.01)   # sessions per site as planned
    k = o.kpis(); p = pred[km * spe:].max(1)
    assert abs(k["p99"] - np.percentile(p, 99)) < 1.0 and abs(k["peak"] - p.max()) < 1.5
    assert o.inst_h == pytest.approx(float((n[km:].sum() + 2 * np.maximum(np.diff(n, axis=0), 0)[km - 1:].sum()) / 60.0), rel=0.03)


def _hier(tmp_path):
    cfg = {"seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0}, "traffic": "traffic/hier_small.yaml",
           "topology": "topology/hier_small.yaml"}
    (tmp_path / "h.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path / "h.yaml"


def test_oracle_price_on_hosting_away_from_the_home_site(tmp_path):
    """solve(away=price): session-hours x extra ms over the home site are charged in the measured window. The
    priced solution hosts less away and needs no fewer instance-hours; the home site itself costs nothing."""
    from upfsim.analysis import oracle as O
    d = O.extract(str(_hier(tmp_path)), 1)
    assert d["dms"].min() == 0.0 and d["dms"].max() > 0.0
    free = O.solve(d, tau=60.0, moves=False, solver="ipm")
    paid = O.solve(d, tau=60.0, moves=False, solver="ipm", away=1.0 / (50000 * 16))
    assert free["status"] == paid["status"] == "Optimal"
    assert paid["away_smh"] < 0.9 * free["away_smh"] and paid["inst_h"] >= free["inst_h"] - 1e-6


def test_distance_bias_prefers_the_home_site(tmp_path):
    """away<b>_<policy>: b UpfOI points per extra ms are added to a UPF's score. With every UPF equally loaded the
    biased policy ranks a home-site UPF first for every bundle; the bias is zero at the home site."""
    from upfsim.registry import make_policy
    _, jobs, _ = runner.prepare(_hier(tmp_path))
    w = runner.make_world(jobs[0]); rng = np.random.default_rng(3)
    from upfsim.smf import SMF
    p = make_policy("away2_jsq-rate300")
    assert p.smf.away_bias == 2.0 and p.name.startswith("away2_")
    s = SMF(p.smf)
    s.reset(w, rng, 1)
    assert s.dms.shape[1] == w.M and s.dms.min() == 0.0 and s.dms.max() > 0.0
    on = np.ones(w.M, bool); view = np.full(w.M, 40.0)
    for v in range(s.dms.shape[0]):
        order = s.choose(0, v, view, None, on)
        assert s.dms[v, order[0]] == 0.0


def test_seeded_start_state_is_the_same_for_every_policy_and_the_oracle(tmp_path):
    """lifecycle.start: home. The sessions at t = 0 sit at their home sites whatever the policy; the serving UPFs
    are sized to them at the run's target; the oracle starts from the same stocks (no free pre-positioning) and its
    replay runs without a warm-up. A run reports its served share of the session-time."""
    from upfsim.analysis import oracle as O
    from upfsim.api import Placement, SMFConfig
    from upfsim.engine import Simulation
    from upfsim.registry import make_policy
    from upfsim.scripted import ScriptedPlacement
    cfg = {"seeds": [1], "time": {"warmup_h": 0.0, "measure_h": 1.0}, "traffic": "traffic/hier_small.yaml",
           "topology": "topology/hier_small.yaml", "lifecycle": {"start": "home"}}
    (tmp_path / "h.yaml").write_text(yaml.safe_dump(cfg))
    _, jobs, _ = runner.prepare(tmp_path / "h.yaml")
    job = jobs[0]; w = runner.make_world(job); life = runner.make_life(job)
    assert life.start == "home"
    sims = [Simulation(w, make_policy(p, job["planners"]), Reactive(target=56.0), life=life, seed=1,
                       source=runner.make_source(job, 1)) for p in ("jsq-rate300", "greedyz@1e-3")]
    assert (sims[0].plant.nb == sims[1].plant.nb).all() and sims[0].plant.nb.sum() > 0
    g, Q = sims[0].ctx.start; S = len(Q)
    per_site = np.stack([sims[0].plant.nb[:, w.upf_site == s].sum((1, 2)) for s in range(S)], 1)
    assert (per_site == g.sum(1)).all()
    home = np.asarray(w.topo.home)[w.locality]
    assert g[np.arange(w.C), :, home].sum() == g.sum()               # nothing overflows here: everything at home
    r = sims[0].run().kpis()
    assert 0.0 < r["served"] <= 1.0 and r["unserved_over"] >= 0.0
    d = O.extract(str(tmp_path / "h.yaml"), 1)
    assert d["k_meas"] == 0 and np.allclose(d["start"].sum(0), g.sum((0, 1)))
    sol = O.solve(d, tau=60.0, moves=False, solver="ipm", keep=True)
    assert sol["status"] == "Optimal"
    m = sol["model"]; N0 = sol["x"][:m["P"]] * O.UNIT                # away stock after epoch 0: at most its arrivals
    arr0 = np.maximum(d["Ntot"][0] - d["kappa"] * d["N0"], 0.0)
    assert N0.sum() <= arr0.sum() + 1.0
    plan = O.to_plan(d, sol, counts=O.integer_schedule(d, sol), target=60.0)
    o = simulate(w, Placement(SMFConfig(), ScriptedPlacement(plan), "oracle"), Scripted(plan), life=life, seed=1,
                 source=runner.make_source(job, 1))
    assert o.inst_h >= sol["inst_h"] - 1e-6 and o.kpis()["served"] == 1.0
