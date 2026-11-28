"""Count-controller decisions on the joint simulator's observations (upfsim).

Each test hands a controller a fabricated per-UPF measurement (uniform load across the serving UPFs of every
site) and checks the direction of its decision: falling load -> scale in, load above target -> scale out
(ordered at once even with a long spin-up), load just under target -> hold."""
import numpy as np
import pytest

from upfsim.api import BOOT, OFF, SERVE, Life, MPCCount, MPCDist, build_scenario

SLOTS = 8


@pytest.fixture(scope="module")
def world():
    return build_scenario(upf_per_site=SLOTS, duration_h=8.0, warmup_h=1.0, noise=None, surge=None)


def _observe(w, m, load, sess=50_000.0, t=12 * 3600.0):
    """m serving UPFs per site, each at UpfOI `load` (40 % session term, as W_S), `sess` sessions each."""
    st = np.full(w.M, OFF)
    for s in range(int(w.upf_site.max()) + 1):
        st[np.where(w.upf_site == s)[0][:m]] = SERVE
    on = st == SERVE
    lm = np.where(on, load, 0.0)
    lc = dict(st=st, t_ready=np.zeros(w.M), t=t, epoch=60.0, ls=0.4 * lm, lmax=lm.copy(),
              n_upf=np.where(on, sess, 0.0), life=Life())
    return lc, lm, on


def _cobs(lc, lm, on):
    """The CountObs a controller would receive for the hand-made observation (lc, lm, on)."""
    from upfsim.obs import CountObs
    return CountObs(t=lc["t"], epoch=lc["epoch"], load=lm, carrying=on, state=lc["st"], t_ready=lc["t_ready"],
                    load_session=lc["ls"], load_max=lc["lmax"], sessions=lc["n_upf"], life=lc["life"],
                    usage={k: v for k, v in lc.items() if k in ("t", "t_obs", "loc_s", "loc_t", "vs_ls", "vs_lt")})


def _controllers(spinup=120.0):
    return [MPCDist(target=48.0, spinup=spinup, slots=SLOTS, margin_q=None),
            MPCCount(target=48.0, spinup=spinup, slots=SLOTS)]


@pytest.mark.parametrize("ctrl", _controllers(), ids=lambda c: c.name)
def test_falling_load_scales_in(world, ctrl):
    lc, lm, on = _observe(world, m=8, load=10.0)        # 8 UPFs at 10 -> ~2 needed at target 48
    out = ctrl.decide(_cobs(lc, lm, on), world).counts.serving
    assert all(d < 8 for d in out.values()), out


@pytest.mark.parametrize("ctrl", _controllers(), ids=lambda c: c.name)
def test_load_above_target_scales_out(world, ctrl):
    lc, lm, on = _observe(world, m=4, load=70.0)
    out = ctrl.decide(_cobs(lc, lm, on), world).counts.serving
    assert all(d > 4 for d in out.values()), out


@pytest.mark.parametrize("ctrl", _controllers(spinup=600.0), ids=lambda c: c.name)
def test_long_spinup_orders_immediately(world, ctrl):
    """With a 10-epoch spin-up nothing can land before h = L; the order must still be placed now."""
    lc, lm, on = _observe(world, m=4, load=70.0)
    out = ctrl.decide(_cobs(lc, lm, on), world).counts.serving
    assert all(d > 4 for d in out.values()), out


@pytest.mark.parametrize("ctrl", _controllers(), ids=lambda c: c.name)
def test_near_target_holds_no_scale_in(world, ctrl):
    lc, lm, on = _observe(world, m=4, load=45.0)         # removing one UPF would put the rest at 60
    out = ctrl.decide(_cobs(lc, lm, on), world).counts.serving
    assert all(d >= 4 for d in out.values()), out


def test_booting_instances_not_reordered(world):
    """A UPF already booting counts towards the plan: MPCDist must not request it twice."""
    ctrl = MPCDist(target=48.0, spinup=600.0, slots=SLOTS, margin_q=None)
    lc, lm, on = _observe(world, m=4, load=55.0)
    first = {}
    first = ctrl.decide(_cobs(lc, lm, on), world).counts.serving
    # mark the extra UPFs as booting (landing in 5 epochs) and decide again on the same measurement
    st = lc["st"].copy(); t_ready = lc["t_ready"].copy()
    for s, d in first.items():
        slots = np.where(world.upf_site == s)[0]
        for j in slots[4:d]:
            st[j] = BOOT; t_ready[j] = lc["t"] + 300.0
    lc2 = dict(lc, st=st, t_ready=t_ready)
    second = ctrl.decide(_cobs(lc2, lm, on), world).counts.serving
    for s in first:
        assert second[s] <= first[s], (first, second)


def test_tail_lets_costly_scale_in_pay_off(world):
    """lam_mig = 1: emptying a 50 k-session UPF costs 50, the 60-min horizon credits only 15 of instance saving,
    so without the tail the planner never scales in; the 6 h move-blocked tail sees the saving persist."""
    lc, lm, on = _observe(world, m=8, load=24.0, t=0.5 * 3600.0)   # night, falling: ~4 needed at 48
    short = MPCDist(target=48.0, slots=SLOTS, margin_q=None, lam_mig=1.0, tail_h=0.0)
    longt = MPCDist(target=48.0, slots=SLOTS, margin_q=None, lam_mig=1.0, tail_h=6.0)
    assert all(d == 8 for d in short.decide(_cobs(lc, lm, on), world).counts.serving.values())
    assert all(d < 8 for d in longt.decide(_cobs(lc, lm, on), world).counts.serving.values())


# ---- fitted demand model (fit-then-predict, no calendar oracle) ----
def _diurnal_series(n, epoch=60.0, seed=0):
    rng = np.random.default_rng(seed)
    t = epoch * np.arange(n)
    lvl = np.exp(0.8 * np.sin(2 * np.pi * t / 86400.0) + 0.3 * np.cos(4 * np.pi * t / 86400.0))
    e = np.zeros((n, 2))
    for k in range(1, n):
        e[k] = 0.9 * e[k - 1] + 0.02 * rng.standard_normal(2)
    return t, np.column_stack([1000 * lvl ** 0.1, 50 * lvl]) * np.exp(e)



def test_fitted_model_learns_daily_ratio_and_persists_before_training():
    from upfsim.api import FittedModel
    t, X = _diurnal_series(3000)
    fm = FittedModel(min_train_days=1.0)
    for k in range(1000):                                    # < 1 day: persistence
        fm.observe(dict(t=t[k], loc_s=X[k:k + 1, 0], loc_t=X[k:k + 1, 1]))
    cr, car = fm.ratios(t[999], 0, [60.0, 360.0])
    assert np.allclose(cr, 1.0) and np.allclose(car, 1.0)
    for k in range(1000, 2400):
        fm.observe(dict(t=t[k], loc_s=X[k:k + 1, 0], loc_t=X[k:k + 1, 1]))
    x = np.array([60.0, 180.0, 360.0])
    _, car = fm.ratios(t[2399], 0, x)
    _, Xc = _diurnal_series(2400 + 361)
    truth = Xc[2399 + x.astype(int), 1] / X[2399, 1]
    assert np.allclose(car, truth, rtol=0.08)


def test_fitted_model_long_horizon_is_bounded_on_unit_root_data():
    """Random-walk residual (unit root): a 6 h (360-step) forecast must stay finite and within the range seen."""
    from upfsim.api import FittedModel
    rng = np.random.default_rng(4)
    n = 2000; t = 60.0 * np.arange(n)
    X = np.exp(np.cumsum(0.05 * rng.standard_normal((n, 2)), 0)) * 100
    fm = FittedModel(min_train_days=1.0)
    for k in range(n):
        fm.observe(dict(t=t[k], loc_s=X[k:k + 1, 0], loc_t=X[k:k + 1, 1]))
    f = fm.forecast(0, 360)
    assert np.all(np.isfinite(f)) and f.max() < 100 * X.max() and f.min() > X.min() / 100


# ---- lifecycle procedure (formulation section 6) on a short run ----
def _short(life, ctrl=None, seed=1):
    from upfsim.api import simulate
    from upfsim.api import Reactive
    from upfsim.api import JSQ
    w = build_scenario(duration_h=8.0, warmup_h=1.0, dt=10.0, upf_per_site=16, surge=None)   # 01:00-08:00: trough
    return simulate(w, JSQ(), ctrl or Reactive(48.0), life=life, seed=seed).kpis()


def test_pure_attrition_never_migrates_out():
    from upfsim.api import Life
    k = _short(Life.attrition())
    assert k["mig_total"]["evac"] == 0 and k["mig_total"]["forced"] == 0


def test_immediate_consolidation_evacuates():
    from upfsim.api import Life
    k = _short(Life.immediate())
    assert k["n_scale_in"] > 0 and k["mig_total"]["evac"] > 0


def test_per_source_budget_caps_all_migration():
    """mu = 10/s: no source can lose more than 600 sessions per epoch, whatever the path."""
    from upfsim.api import Life
    k_lo = _short(Life.immediate(mu=10.0)); k_hi = _short(Life.immediate(mu=1000.0))
    assert k_lo["mig_total"]["evac"] + k_lo["mig_total"]["fill"] > 0
    assert k_lo["max_src_out_epoch"] <= 10.0 * 60.0 + 1e-9
    assert k_hi["max_src_out_epoch"] <= 1000.0 * 60.0 + 1e-9
    assert (k_lo["drain_s_mean"] or 0) > (k_hi["drain_s_mean"] or 0)


def test_release_overhead_charged():
    from upfsim.api import Life
    k0 = _short(Life.immediate()); k1 = _short(Life.immediate(release_s=600.0))
    assert k1["inst_h"] > k0["inst_h"]


# ---- placement-regime study (formulation section 11.1) ----

def test_site_slot_limit_is_never_exceeded():
    """A capacity-limited site never boots beyond its usable slots, even under a 3x local rush."""
    from upfsim.api import simulate
    from upfsim.api import Reactive
    from upfsim.api import JSQ
    w = build_scenario(duration_h=4.0, warmup_h=1.0, upf_per_site=16, surge=(0, 3.0), surge_h=(1.5, 3.5),
               site_slots=[3, 16, 16, 16])
    seen = []

    class Spy(Reactive):
        def decide(self, obs, w_):
            seen.append(int(((w_.upf_site == 0) & (obs.state != OFF)).sum()))
            return super().decide(obs, w_)
    simulate(w, JSQ(), Spy(30.0), life=Life(), seed=1)
    assert max(seen) <= 3


def test_capacity_factor_scales_site_capacity():
    w = build_scenario(duration_h=2.0, warmup_h=1.0, upf_per_site=4, cap_factor=[2, 1, 1, 1])
    assert np.allclose(w.t_cap[w.upf_site == 0], 2 * w.t_cap[w.upf_site == 1])
    assert np.allclose(w.s_cap[w.upf_site == 0], 2 * w.s_cap[w.upf_site == 1])


def test_smoothed_view_defaults_to_raw_load():
    """With no view_tau the SMF view is the raw instantaneous load (results of earlier runs unchanged)."""
    from upfsim.api import JSQSmooth
    from upfsim.api import JSQ
    a = _short(Life(), seed=2)
    import upfsim.engine as js
    from upfsim.api import Reactive
    w = build_scenario(duration_h=8.0, warmup_h=1.0, dt=10.0, upf_per_site=16, surge=None)
    p = JSQSmooth(1e-9); p.view_tau = 0.0
    b = js.simulate(w, p, Reactive(48.0), life=Life(), seed=2).kpis()
    assert a["p99"] == b["p99"] and a["inst_h"] == b["inst_h"]


def test_joint_mpc_plans_valid_splits_and_scales():
    """The joint MPC solves every epoch, its arrival split is a distribution over each group's eligible sites,
    and it serves a short run without failures."""
    from upfsim.api import FittedModel, JointMPC, Placement, Planner, elig_groups, simulate
    from upfsim.smf import SMFConfig
    w = build_scenario(duration_h=3.0, warmup_h=1.0, upf_per_site=16, surge=None)
    j = JointMPC(48.0, slots=16, model=FittedModel())
    pl = Placement(SMFConfig(view="ewma", view_tau_s=300.0), Planner(), "joint-mpc")
    out = simulate(w, pl, j, life=Life(), seed=1)
    assert j.failures == 0 and j.P is not None
    for (sites, _), pg in zip(elig_groups(w), j.P):
        assert abs(pg.sum() - 1) < 1e-6 and np.all(pg[np.setdiff1d(np.arange(len(pg)), sites)] == 0)
    assert np.percentile(out.worst, 99) < 80


def test_two_tier_fit_never_reads_the_calendar():
    """The look-ahead two-tier reads only its fitted forecaster: modulation is replaced during planning."""
    from upfsim.api import simulate, two_tier_fit
    from upfsim.api import Reactive
    w = build_scenario(duration_h=2.0, warmup_h=1.0, upf_per_site=16, surge=None)
    calls = []
    real = w.modulation
    w.modulation = lambda t: (calls.append(t), real(t))[1]
    p = two_tier_fit(horizon_h=(0.0, 1.0))
    simulate(w, p, Reactive(48.0), life=Life(), seed=1)
    assert calls == []


# ---- MPC-dist batched evaluation == the original per-sample loop ----
@pytest.mark.parametrize("fill", [True, False])
def test_after_count_batch_matches_scalar(fill):
    rng = np.random.default_rng(0)
    m = 8
    E = rng.uniform(0.0, 70.0, (25, m)); E[3] = 0.0; E[4, :3] = 0.0          # include empty / degenerate rows
    sess = rng.integers(0, 60_000, m).astype(float)
    for a in range(1, 13):
        Lb, mb = MPCDist._after_count_batch(E, sess, a, fill, 48.0)
        for r in range(len(E)):
            L, mv = MPCDist._after_count(E[r], sess, a, fill, 48.0)
            assert np.array_equal(Lb[r], L) and mb[r] == mv, (a, r)


def _uneven_observe(w, rng, m=5, t=9 * 3600.0):
    lc, lm, on = _observe(w, m, 1.0, t=t)
    lm = np.where(on, rng.uniform(20.0, 75.0, w.M), 0.0)
    lc.update(ls=0.4 * lm * rng.uniform(0.6, 1.4, w.M), lmax=lm.copy(),
              n_upf=np.where(on, rng.integers(5_000, 60_000, w.M), 0).astype(float))
    return lc, lm, on


@pytest.mark.parametrize("fill", [True, False])
def test_mpc_dist_vectorized_decide_matches_loop(world, fill):
    """Same counts and same predicted worst UPF from both evaluations, at the default horizon (60 fine steps
    plus the 6 h tail), on uneven per-UPF loads, for several observation draws."""
    rng = np.random.default_rng(1)
    for _ in range(4):
        lc, lm, on = _uneven_observe(world, rng)
        lc["life"] = Life(fill_assist=fill)
        out = []
        for vec in (True, False):
            c = MPCDist(target=48.0, slots=SLOTS, lam_mig=0.2, vectorized=vec)
            d = c.decide(_cobs(lc, lm, on), world).counts.serving
            out.append((d, dict(c.margin.pred)))
        assert out[0] == out[1]


def test_mpc_dist_vectorized_simulation_matches_loop():
    """End to end: identical KPIs from a short run under either evaluation (short horizon to keep it fast)."""
    k = [_short(Life(), MPCDist(target=48.0, slots=16, margin_q=None, lam_mig=0.2, H=8, tail_h=1.0,
                               vectorized=v))
         for v in (True, False)]
    for d in k:
        d.pop("wall")                              # run time differs by design
    assert k[0] == k[1]


# ---- migration scope and standards-only lifecycle (formulation item 12) ----
def _short_k(pol, life):
    import json as _json
    from upfsim.api import simulate
    from upfsim.api import Reactive
    w = build_scenario(duration_h=8.0, warmup_h=1.0, dt=10.0, upf_per_site=16, surge=None)
    k = simulate(w, pol, Reactive(48.0), life=life, seed=1).kpis(); k.pop("wall")
    return _json.loads(_json.dumps(k, default=float))


def _ref_policies():
    from upfsim.api import JSQ, GreedyMig, TwoTier
    # evac_scope="any": the reference was recorded before the default became "site_first" (v4, 2026-11-10)
    a = dict(evac_scope="any")
    return {"jsq_default": (JSQ(), Life(**a)), "jsq_immediate": (JSQ(), Life.immediate(**a)),
            "greedy": (GreedyMig(budget=5e-4), Life(**a)), "twotier_mig": (TwoTier(mig=5e-4), Life(**a))}


def test_default_evacuation_is_site_first_and_crosses_less():
    from upfsim.api import JSQ
    assert Life().evac_scope == "site_first"
    k_any, k_sf = _short_k(JSQ(), Life(evac_scope="any")), _short_k(JSQ(), Life())
    assert k_sf["mig_total"]["evac"] > 0
    assert k_sf["mig_x_total"]["evac"] < k_any["mig_x_total"]["evac"]


@pytest.mark.parametrize("key", ["jsq_default", "jsq_immediate", "greedy", "twotier_mig"])
def test_default_path_matches_pre_scope_reference(key):
    """Defaults reproduce the recorded reference (tests/data/joint_default_ref.json). Re-recorded 2026-11-09 after two
    intended changes: arrivals' chunk compositions drawn per step (same law, new random stream) and load-aware
    fill-assist. Before that it pinned the code from before migration-scope accounting. Re-recorded 2026-11-11: fill-assist draws donor sessions without replacement in both information modes (the oracle path walked the
    classes in array order, which under-drew the later ones), and TWO-TIER rounds receivers by largest remainder.
    Re-recorded 2026-11-17: named random streams and per-slot burst streams; twotier_mig again in
    stage 5c, when TWO-TIER's v4 switches (survivor_bound, v0_floor) were removed and their corrected values fixed."""
    import json as _json
    from pathlib import Path
    ref = _json.load(open(Path(__file__).parent / "data" / "joint_default_ref.json"))[key]
    pol, life = _ref_policies()[key]
    k = _short_k(pol, life)
    x = {kk: k.pop(kk) for kk in ("mig_x_total", "mig_x_per_sess_day")}
    assert k.pop("cap_h") == pytest.approx(k["inst_h"])  # uniform fleet: capacity-weighted = per-instance
    for extra in ("routine_requested", "n_scale_out", "n_reuse", "drain_departures", "exposure", "sat_time",
                  "sat_pairs", "routine_blind", "mig_cost", "served", "unserved_over", "by_day"):   # instrumentation added after the reference was recorded
        k.pop(extra)
    assert k == ref
    for kind, v in x["mig_x_total"].items():           # cross-site counts are a subset of the totals
        assert 0 <= v <= k["mig_total"][kind]
    assert x["mig_x_total"]["fill"] == 0               # fill-assist is intra-site by construction


def test_site_only_evacuation_never_crosses_sites():
    from upfsim.api import JSQ
    k = _short_k(JSQ(), Life(evac_scope="site_only"))
    assert k["mig_total"]["evac"] > 0 and k["mig_x_total"]["evac"] == 0


def test_site_scoped_routine_migration_stays_in_site():
    from upfsim.api import GreedyMig, TwoTier
    kg = _short_k(GreedyMig(budget=5e-4, scope="site"), Life())
    kt = _short_k(TwoTier(mig=5e-4, cross="forbid"), Life())
    for k in (kg, kt):
        assert k["mig_total"]["routine"] > 0 and k["mig_x_total"]["routine"] == 0


def test_cross_site_cost_reduces_cross_site_lp_moves():
    from upfsim.api import TwoTier
    k0 = _short_k(TwoTier(mig=5e-4), Life())
    k1 = _short_k(TwoTier(mig=5e-4, lam_cross=10.0), Life())
    assert k1["mig_x_total"]["routine"] <= k0["mig_x_total"]["routine"]


def test_standards_lifecycle_never_migrates():
    from upfsim.api import JSQ
    k = _short_k(JSQ(), Life.standards(T_d=1800.0))
    assert k["mig_total"]["fill"] == 0 and k["mig_total"]["evac"] == 0 and k["mig_total"]["routine"] == 0
    assert k["n_scale_in"] > 0                          # scale-ins still complete (attrition, then release)


def test_site_first_reconcile_runs_and_counts_consistently():
    from upfsim.api import GreedyMig
    k = _short_k(GreedyMig(budget=5e-4), Life(site_first_reconcile=True))
    assert 0 <= k["mig_x_total"]["routine"] <= k["mig_total"]["routine"]

# ---- item 15: rate-smoothed SMF view; item 16: risk-aware greedy ----
def test_rate_view_with_vanishing_tau_matches_raw_jsq():
    """Smoothing the per-session rate with tau -> 0 reproduces the raw view (up to rounding), so raw JSQ's
    trajectory and KPIs are recovered."""
    from upfsim.api import JSQSmooth
    import upfsim.engine as js
    from upfsim.api import Reactive
    a = _short(Life(), seed=2)
    w = build_scenario(duration_h=8.0, warmup_h=1.0, dt=10.0, upf_per_site=16, surge=None)
    b = js.simulate(w, JSQSmooth(1e-9, "rate"), Reactive(48.0), life=Life(), seed=2).kpis()
    assert abs(a["p99"] - b["p99"]) < 0.5 and abs(a["inst_h"] - b["inst_h"]) <= 0.01 * a["inst_h"]


def test_jsq_risk_prefers_low_burst_sd_and_reduces_to_jsq():
    """JSQ-RISK = the standard SMF with a planner bias z * sd_j: z = 0 orders as JSQ; a low-sd UPF wins a tie."""
    from upfsim.decisions import PlacementAdvice
    from upfsim.smf import SMF, SMFConfig
    w = build_scenario(upf_per_site=4, duration_h=2.0, warmup_h=0.5, cap_factor=[1, 2, 1, 1])
    rng = np.random.default_rng(0)
    on = np.ones(w.M, bool); view = rng.uniform(40, 60, w.M)
    r = SMF(SMFConfig()); r.reset(w, rng, 1); r.apply(PlacementAdvice(load_bias=0.0 * rng.uniform(0, 5, w.M)))
    j = SMF(SMFConfig()); j.reset(w, rng, 1)
    for v in range(w.V):
        assert np.array_equal(r.choose(0, v, view, None, on), j.choose(0, v, view, None, on))
    r = SMF(SMFConfig()); r.reset(w, rng, 1)
    r.apply(PlacementAdvice(load_bias=2.33 * np.where(w.upf_site == 1, 0.1, 5.0)))      # big UPFs: low relative burst sd
    flat = np.full(w.M, 50.0)
    region = [v for v in range(w.V) if w.elig[np.where(w.bundle == v)[0][0]].all()]
    assert region and all(w.upf_site[r.choose(0, v, flat, None, on)[0]] == 1 for v in region)


def test_fill_assist_brings_new_upfs_to_the_site_mean_load():
    """Load-aware fill-assist: after a scale-out at site 0 (4 -> 8 UPFs), the new UPFs are filled to the site's mean
    LOAD (not session count) from the above-mean peers, so the site's spread of UPF loads closes."""
    from upfsim.api import SERVE, simulate

    class Step:
        name = "step"

        def __init__(self):
            self.rec = []

        def initial(self, w):
            return np.array([i % 16 < 4 for i in range(w.M)])

        def decide(self, obs, w):
            t, lm = obs.t, obs.load
            js = np.where((w.upf_site == 0) & (obs.state == SERVE))[0]
            self.rec.append((t, lm[js].copy()))
            from upfsim.decisions import CountDecision, Decision
            return Decision(counts=CountDecision({0: 8 if t >= 2 * 3600.0 else 4, 1: 4, 2: 4, 3: 4}))

    from upfsim.api import JSQ
    w = build_scenario(duration_h=4.0, warmup_h=1.0, dt=10.0, upf_per_site=16, surge=None)
    ctl = Step()
    k = simulate(w, JSQ(), ctl, life=Life(), seed=3)
    assert k.mig["fill"] > 0
    late = [x for t, x in ctl.rec if t >= 3 * 3600.0]
    assert late and all(len(x) == 8 for x in late)
    spread = np.mean([x.max() - x.min() for x in late])
    assert spread < 5.0, spread                        # UpfOI points; balanced up to bursts
