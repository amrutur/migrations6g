"""Planner corrections and options: survivor bound, variance floor, cross-site budgets, clipping."""
import numpy as np

from upfsim.api import Life, Reactive, build_scenario, simulate
from upfsim.obs import Obs
from upfsim.placement import GreedyMigPlanner, TwoTierPlanner


def _setup(seed=0, sessions=6):
    """A small world whose type counts are tiny, so the survivor bound binds."""
    w = build_scenario(upf_per_site=4, duration_h=2.0, warmup_h=0.5, surge=None)
    rng = np.random.default_rng(seed)
    n = np.zeros((w.C, w.M), np.int64)
    n[:, :8] = rng.integers(0, sessions, (w.C, 8))                   # sessions on sites 0 and 1 only
    on = np.zeros(w.M, bool); on[:12] = True
    obs = Obs(60.0, n.copy(), w.m0.copy(), w.s0 ** 2, np.full(w.V, 50.0), np.zeros(w.M), np.zeros(w.M), on)
    return w, n, obs


def _delta(dec, w):
    """The (C, M) change a planner's decision requests, or None."""
    from upfsim.decisions import delta_from_moves
    if dec is None or dec.placement is None or not dec.placement.moves:
        return None
    return delta_from_moves(dec.placement.moves, w)


def test_survivor_bound_keeps_the_modelled_population_nonnegative():
    w, n, obs = _setup()
    p = TwoTierPlanner(mig=0.5); p.reset(w, np.random.default_rng(1), 1)
    d = _delta(p.plan(obs, n.copy()), w)
    if d is not None:
        out = np.maximum(-d, 0)
        keep = np.floor(n * np.exp(-60.0 / w.hold)[:, None])
        assert np.all(out <= keep + 1e-9)


def test_cross_site_budget_caps_lp_and_greedy_moves():
    w, n, obs = _setup(sessions=40)
    total = n.sum()
    for p in (TwoTierPlanner(mig=0.2, cross_budget=0.01), GreedyMigPlanner(budget=0.2, tol=0.0, cross_budget=0.01)):
        p.reset(w, np.random.default_rng(2), 1)
        d = _delta(p.plan(obs, n.copy()), w)
        if d is None:
            continue
        nS = int(w.upf_site.max()) + 1
        net = np.stack([d[:, w.upf_site == s].sum(1) for s in range(nS)], 1)   # (C, S) net inflow
        crossed = np.maximum(-net, 0).sum()
        assert crossed <= 0.01 * total + 2


def test_routine_requests_are_reported_and_at_least_the_executed_moves():
    from upfsim.placement import TwoTier
    w = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None)
    k = simulate(w, TwoTier(mig=1e-2), Reactive(48.0), life=Life(mu=50.0), seed=1).kpis()
    assert k["routine_requested"] >= k["mig_total"]["routine"] > 0


def test_count_fill_rule_runs_and_differs_from_load_rule():
    from upfsim.placement import JSQ
    w = build_scenario(upf_per_site=16, duration_h=4.0, warmup_h=1.0, surge=None)
    ka = simulate(w, JSQ(), Reactive(48.0), life=Life(), seed=3).kpis()          # two scale-outs in this run
    kc = simulate(w, JSQ(), Reactive(48.0), life=Life(fill_rule="count"), seed=3).kpis()
    assert kc["mig_total"]["fill"] > 0 and kc["mig_total"]["fill"] != ka["mig_total"]["fill"]


def test_heaviness_redraw_conserves_class_counts_and_mixes_toward_the_prior():
    from upfsim.placement import JSQ
    dbg_a, dbg_b = [], []
    w = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None)
    simulate(w, JSQ(), Reactive(48.0), life=Life(), seed=4, debug=dbg_a)
    w2 = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None, heaviness_redraw_h=0.05)
    simulate(w2, JSQ(), Reactive(48.0), life=Life(), seed=4, debug=dbg_b)
    prior = w.spec.heaviness.p
    def gap(dbg):
        """Mean L1 distance of each (class, UPF) type mix from the prior, relative to multinomial sampling noise."""
        n = dbg[-1]["n"]; g = []
        for v in range(w.V):
            cs = np.where(w.bundle == v)[0]; tot = n[cs].sum(0)
            for j in np.where(tot >= 500)[0]:
                noise = np.sqrt(2 / np.pi) * np.sqrt(prior * (1 - prior) / tot[j]).sum()
                g.append(np.abs(n[cs, j] / tot[j] - prior).sum() / noise)
        return np.mean(g)
    # with frequent re-draws each UPF's mix is the prior up to sampling noise (the fill-assist draw is unbiased, so
    # without re-draws it is close too; the earlier array-order fill walk was not -- )
    assert gap(dbg_b) < 1.5 and gap(dbg_a) < 3.0
    w3 = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None, heaviness_redraw_h=None)
    k1 = simulate(w3, JSQ(), Reactive(48.0), life=Life(), seed=4).kpis()
    k2 = simulate(w, JSQ(), Reactive(48.0), life=Life(), seed=4).kpis()
    assert k1["p99"] == k2["p99"]                      # off: unchanged


def test_receiver_rate_limit_caps_inflow():
    """With at most 2 sessions/s into any UPF, each scale-out's fill (60 s epochs) is capped at 120 sessions per epoch."""
    from upfsim.placement import JSQ
    w = build_scenario(upf_per_site=16, duration_h=4.0, warmup_h=1.0, surge=None)
    k0 = simulate(w, JSQ(), Reactive(48.0), life=Life(), seed=2).kpis()
    k1 = simulate(w, JSQ(), Reactive(48.0), life=Life(mu_recv=2.0), seed=2).kpis()
    assert k1["mig_total"]["fill"] < 0.5 * k0["mig_total"]["fill"]


def test_cpu_spread_sets_class_intensities_with_traffic_weighted_mean_one():
    from upfsim import config as C, runner
    cfg = C.expand(C.load(data={"seeds": [1], "sweep": {"target": [48]}, "traffic": {"cpu_spread": 23.0}}))[0]
    w = runner.make_world(cfg)
    assert abs(w.cpu_int.max() / w.cpu_int.min() - 23.0) < 1e-9
    v = w.bundle; wt = np.array([w.spec.classes[i].s_bar * w.spec.classes[i].r_bar for i in range(w.V)])
    per_v = w.cpu_int[[np.where(v == i)[0][0] for i in range(w.V)]]
    assert abs((wt * per_v).sum() / wt.sum() - 1.0) < 1e-9


def test_cpu_spread_one_changes_nothing_and_spread_changes_true_load():
    from upfsim.placement import JSQ
    a = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None)
    b = build_scenario(upf_per_site=16, duration_h=3.0, warmup_h=1.0, surge=None, cpu_spread=1.0)
    ka = simulate(a, JSQ(), Reactive(48.0), life=Life(), seed=5).kpis()
    kb = simulate(b, JSQ(), Reactive(48.0), life=Life(), seed=5).kpis()
    assert ka["p99"] == kb["p99"]
    from upfsim import config as C, runner
    cfg = C.expand(C.load(data={"seeds": [5], "sweep": {"target": [48]}, "traffic": {"cpu_spread": 23.0, "events": {0: {"window_h": [2.0, 2.5]}}},
                                "time": {"warmup_h": 1.0, "measure_h": 2.0}}))[0]
    r = runner.run_job(cfg)
    assert "error" not in r and np.isfinite(r["p99"])


def test_fill_release_breaks_sessions_instead_of_migrating():
    """Standards-compatible fill: same fill rule, but the donor sessions are released and re-established."""
    from upfsim.placement import JSQ
    import dataclasses
    w = build_scenario(upf_per_site=16, duration_h=2.0, warmup_h=0.05, surge=None)
    base = Life.deadline(3600.0, evac_release=True)              # start with one UPF per site: scale-outs follow
    k_mig = simulate(w, JSQ(), Reactive(44.0, start=1), life=base, seed=3).kpis()
    k_rel = simulate(w, JSQ(), Reactive(44.0, start=1), life=dataclasses.replace(base, fill_release=True),
                      seed=3).kpis()
    assert k_mig["mig_total"]["fill"] > 0
    assert "fill" not in k_rel["mig_total"] and k_rel["mig_total"]["fill_rel"] > 0
    assert k_rel["mig_total"]["routine"] == 0 and k_rel["mig_total"]["evac"] == 0
    from upfsim import config as C
    cfg = C.load(data={"lifecycle": {"preset": "standards_fill"}})
    assert cfg["lifecycle"]["fill_release"] and cfg["lifecycle"]["fill_assist"] and cfg["lifecycle"]["evac_release"]
