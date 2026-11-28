"""Report-mode information structure: planners see only what the network reports."""
import numpy as np

from upfsim.api import Life, Reactive, build_scenario, simulate
from upfsim.placement import Placement, Planner
from upfsim.smf import SMFConfig


def _run(d_u, hours=3.0):
    w = build_scenario(duration_h=hours, warmup_h=1.0, upf_per_site=16, surge=None)
    dbg = []
    simulate(w, Placement(SMFConfig(), Planner(), "jsq"), Reactive(48.0), life=Life(), seed=3, obs_mode="report",
              d_u=d_u, debug=dbg)
    return w, [d for d in dbg if d["t"] > 0]


def test_zero_delay_shows_planners_the_true_counts():
    _, dbg = _run(0.0, hours=2.0)
    assert dbg and all(np.array_equal(d["n"], d["n_obs"]) for d in dbg)


def test_without_usage_reports_the_type_mix_is_the_prior():
    """d_u longer than the run: planners never learn session types, so each (class, UPF) count is split by the
    prior heaviness mix (largest-remainder rounding), whatever the true mix."""
    w, dbg = _run(1e9)
    prior = w.spec.heaviness.p
    for d in dbg[-3:]:
        n = d["n_obs"]
        for v in range(w.V):
            cs = np.where(w.bundle == v)[0]; tot = n[cs].sum(0)
            for j in np.where(tot >= 200)[0]:
                assert np.allclose(n[cs, j] / tot[j], prior, atol=2.0 / tot[j])


def test_planner_counts_are_exact_per_visible_class_but_types_differ():
    """The SMF knows how many sessions of each class sit on each UPF; only the heaviness mix is hidden."""
    w, dbg = _run(1e9, hours=2.0)
    differ = False
    for d in dbg:
        for v in range(w.V):
            cs = np.where(w.bundle == v)[0]
            assert np.array_equal(d["n"][cs].sum(0), d["n_obs"][cs].sum(0))
        differ |= not np.array_equal(d["n"], d["n_obs"])
    assert differ


def test_delayed_reports_reveal_the_mix_of_older_sessions():
    """With d_u = 10 min the believed mix is the true mix of 10 min ago (closer to the truth than the prior)."""
    w, dbg = _run(600.0)
    late = [d for d in dbg if d["t"] >= 2 * 3600]
    err_b = np.mean([np.abs(d["n_obs"] - d["n"]).sum() for d in late])
    _, dbg_p = _run(1e9)
    err_p = np.mean([np.abs(d["n_obs"] - d["n"]).sum() for d in dbg_p if d["t"] >= 2 * 3600])
    assert err_b < 0.5 * err_p


def test_report_mode_runs_with_observation_error():
    w = build_scenario(duration_h=2.0, warmup_h=1.0, upf_per_site=16, surge=None)
    k = simulate(w, Placement(SMFConfig(), Planner(), "jsq"), Reactive(48.0), life=Life(), seed=1,
                  obs_mode="report", d_u=300.0, obs_err=0.02).kpis()
    assert np.isfinite(k["p99"]) and k["inst_h"] > 0


# ---- execution and timing at the observation boundary --------------------------------
def _run_mig(d_u, hours=3.0, seed=3):
    from upfsim.registry import make_policy
    w = build_scenario(duration_h=hours, warmup_h=1.0, upf_per_site=16, surge=None)
    dbg = []
    simulate(w, make_policy("greedyr@1e-2"), Reactive(48.0), life=Life(), seed=seed, obs_mode="report",
              d_u=d_u, debug=dbg)
    return w, [d for d in dbg if d["t"] > 0]


def _heaviest(w):
    return np.array([np.where(w.bundle == v)[0][-1] for v in range(w.V)])


def test_without_reports_routine_moves_cannot_select_hidden_types():
    """d_u longer than the run: no session is ever classified, so a type-directed request cannot pick heavy sessions;
    the executed hidden-type mix of routine moves is the population's (the heaviest type holds 1 % of sessions)."""
    w, dbg = _run_mig(1e9)
    mv = sum(d["moved"] for d in dbg)
    assert mv.sum() > 2000
    share = mv[_heaviest(w)].sum() / mv.sum()
    assert share < 0.03


def test_with_reports_routine_moves_can_select_reported_types():
    """d_u = 0: every established session is classified, and greedy migration moves heavy ones preferentially."""
    w, dbg = _run_mig(0.0)
    mv = sum(d["moved"] for d in dbg)
    assert mv[_heaviest(w)].sum() / mv.sum() > 0.05


def test_unreported_sessions_stay_unreported_when_moved():
    """Status follows a session through a move: without reports every session stays unreported, migrations included;
    with d_u = 5 min the unreported count never exceeds the sessions present."""
    _, dbg = _run_mig(1e9, hours=2.0)
    assert all(np.array_equal(d["unrep"], d["n"]) for d in dbg)
    _, dbg = _run_mig(300.0, hours=2.0)
    assert all((d["unrep"] >= 0).all() and (d["unrep"] <= d["n"]).all() for d in dbg)
    assert any(d["unrep"].sum() > 0 for d in dbg)


def test_usage_aggregates_reach_planners_only_after_the_delay():
    """Per-type rates and variances shown to planners: never the measured ones without reports, and with d_u the
    ones measured d_u earlier."""
    w, dbg = _run(1e9, hours=2.0)
    for d in dbg:
        assert np.array_equal(d["m_hat_obs"], w.m0) and np.array_equal(d["v_hat_obs"], w.s0 ** 2)
    _, dbg = _run(300.0, hours=2.0)
    by_t = {round(d["t"]): d for d in dbg}
    checked = 0
    for d in dbg:
        old = by_t.get(round(d["t"] - 300.0))
        if old is not None and d["t"] > 600:
            assert np.allclose(d["m_hat_obs"], old["m_hat_raw"]); checked += 1
    assert checked > 10


# ---- blind routine moves must not get their destination by hidden type -----------------------
def test_blind_destinations_follow_the_source_mix():
    """A worked case: 10,000 unreported sessions in four hidden bins (5,000/4,000/900/100), planned inflow
    split equally between a receiver at the source's site and one elsewhere. Each receiver must get the source mix
    in expectation (the old executor sent all of bin 1 locally and bins 2-4 remotely)."""
    from upfsim.migration import deal_blind, route_receivers
    site = np.array([0, 0, 1])                                  # UPF 0 = source, 1 = local receiver, 2 = remote
    plan = route_receivers(np.array([0, 5000, 5000]), site, 0, 10000)
    assert plan == [(1, 5000, True), (2, 5000, False)]
    src = np.array([5000, 4000, 900, 100])
    rng = np.random.default_rng(0)
    loc = np.zeros(4); rem = np.zeros(4); R = 200
    for _ in range(R):
        P = np.zeros((4, 2, 1), np.int64); P[:, 1, 0] = src     # (type, [reported, unreported cohort], branch)
        parts, rest = deal_blind(P, [a for _, a, _ in plan], rng)
        assert rest.sum() == 0 and parts[0].sum() == 5000 and parts[1].sum() == 5000
        assert (parts[0][:, 0].sum() == 0) and (parts[1][:, 0].sum() == 0)   # unreported sessions stay unreported
        loc += parts[0].reshape(4, -1).sum(1); rem += parts[1].reshape(4, -1).sum(1)
    np.testing.assert_allclose(loc / R, src / 2, rtol=0.05)
    np.testing.assert_allclose(rem / R, src / 2, rtol=0.05)


def test_blind_destinations_do_not_depend_on_hidden_labels():
    """Relabelling the hidden types of the unreported pool permutes the per-type destination counts and changes
    nothing else: with the same random stream, receiver k's count of (relabelled) type pi(i) equals its count of
    type i before relabelling, and the heavy share sent remotely equals its share of the pool in expectation."""
    from upfsim.migration import deal_blind
    src = np.array([90, 10])                                    # 90 light, 10 heavy; two 50-session destinations
    perm = np.array([1, 0])
    P = np.zeros((2, 1), np.int64); P[:, 0] = src
    Q = np.zeros((2, 1), np.int64); Q[perm, 0] = src
    hr_a = hr_b = 0
    for s in range(2000):
        a, _ = deal_blind(P, [50, 50], np.random.default_rng(s))
        b, _ = deal_blind(Q, [50, 50], np.random.default_rng(10_000 + s))
        assert a[0].sum() == b[0].sum() == 50 and a[1].sum() == b[1].sum() == 50
        hr_a += int(a[1][1, 0]); hr_b += int(b[1][perm[1], 0])  # heavy sessions sent to the second destination
    assert abs(hr_a / 2000 - 5.0) < 0.3 and abs(hr_b / 2000 - 5.0) < 0.3   # old executor: 10 under one labelling


def test_without_reports_cross_site_moves_carry_the_moved_mix():
    """End to end at the capped site with no usage reports: the hidden heavy share among cross-site routine moves
    equals that among all routine moves (destination blind to type), within sampling error."""
    from upfsim.registry import make_policy
    w = build_scenario(duration_h=3.0, warmup_h=1.0, upf_per_site=16, surge=None)
    dbg = []
    simulate(w, make_policy("greedyr@1e-2"), Reactive(48.0), life=Life(), seed=5, obs_mode="report", d_u=1e9,
              debug=dbg)
    mv = sum(d["moved"] for d in dbg if d["t"] > 0); mx = sum(d["moved_x"] for d in dbg if d["t"] > 0)
    assert mv.sum() > 2000
    light = np.array([np.where(w.bundle == v)[0][0] for v in range(w.V)])
    if mx.sum() > 200 and mx.sum() < mv.sum() - 200:            # both local and remote destinations used
        p_all, p_x = mv[light].sum() / mv.sum(), mx[light].sum() / mx.sum()
        se = np.sqrt(p_all * (1 - p_all) / mx.sum())
        assert abs(p_x - p_all) < 5 * se
