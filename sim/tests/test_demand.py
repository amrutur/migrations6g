"""Verification tests for the demand plant (docs/demand_model.md, section 10)."""
import numpy as np
import pytest

from upfsim.demand import (DAY, ClassSpec, DemandPlant, DemandSpec, DwellLaw, Heaviness, NoiseSpec,
                                    daily_template)


def _spec(**kw):
    base = dict(classes=[ClassSpec(0, 20000.0, 0.065), ClassSpec(1, 8000.0, 0.065)],
                loc_types=["residential", "business"], dt=60.0)
    base.update(kw)
    return DemandSpec(**base)


def test_template_range_and_timing():
    g = daily_template("residential", 1440)
    assert g.min() == pytest.approx(0.0) and g.max() == pytest.approx(1.0)
    assert 4.0 <= np.argmin(g) / 60.0 <= 5.0 and 20.0 <= np.argmax(g) / 60.0 <= 21.0
    gb = daily_template("business", 1440)
    assert 4.0 <= np.argmin(gb) / 60.0 <= 5.0 and 12.5 <= np.argmax(gb) / 60.0 <= 13.5


def test_dwell_law_moments():
    d = DwellLaw((0.2, 0.8), (1800.0, 86400.0))
    assert d.mean == pytest.approx(0.2 * 1800 + 0.8 * 86400)
    assert d.scv > 1.0
    e = DwellLaw((1.0,), (3600.0,))
    assert e.scv == pytest.approx(1.0) and e.residual_mean() == pytest.approx(3600.0)
    assert d.residual_mean() > d.mean              # survivors are mostly long-lived


def test_heaviness_mean_one_and_skew():
    hv = Heaviness(1.0)
    assert float(hv.p @ hv.h) == pytest.approx(1.0, rel=1e-9)
    assert np.all(np.diff(hv.h) > 0)
    assert hv.p[-1] * hv.h[-1] == pytest.approx(0.094, abs=0.01)    # top 1 % carry ~9 % at sigma = 1


def test_delta_t_identity_exact():
    p = DemandPlant(_spec(), seed=3)
    for _ in range(200):
        o = p.step()
        assert np.allclose(o["throughput"] - o["throughput_prev"], o["dt_terms"].sum(0), rtol=1e-12, atol=1e-9)
        assert np.allclose(o["sessions"], p.n.sum((1, 2)))


@pytest.mark.parametrize("dt", [1.0, 60.0, 600.0, 3600.0])
def test_littles_law_any_dt(dt):
    """Flat profile (R = 1): mean occupancy = s_bar for every dt, including dt > short-branch mean."""
    sp = _spec(peak_trough=1.0, noise=None, dt=dt, dwell=DwellLaw((0.5, 0.5), (300.0, 7200.0)))
    p = DemandPlant(sp, seed=1)
    n = int(2 * DAY / dt)
    S = np.array([p.step()["sessions"] for _ in range(n)])
    assert np.allclose(S.mean(0) / p.s_bar, 1.0, atol=0.02)


def test_profile_backsolve_feasible():
    """Short dwell: realised occupancy follows the target D^beta profile."""
    sp = _spec(beta=1.0, dwell=DwellLaw((1.0,), (600.0,)), noise=None)
    p = DemandPlant(sp, seed=0)
    assert p.infeasible == 0.0
    assert np.allclose(p.c_real, p.c_target, atol=1e-6)


def test_profile_backsolve_infeasible_is_clipped_and_reported():
    """Day-scale dwell cannot carry a 6x daily swing in the count: lambda clips at 0 and that is reported."""
    sp = _spec(beta=1.0, noise=None)
    p = DemandPlant(sp, seed=0)
    assert p.infeasible > 0.0 and np.all(p.lam_unit >= 0)
    swing = p.c_real.max(1) / p.c_real.min(1)
    assert np.all(swing < 6.0)


def test_default_count_nearly_flat_and_throughput_swings():
    """Defaults (beta 0.1, R 6, 30 min / 24 h dwell): count swing small, throughput swing ~R."""
    p = DemandPlant(_spec(noise=None), seed=2)
    out = [p.step() for _ in range(int(DAY / 60.0))]
    S = np.array([o["sessions"][0] for o in out]); T = np.array([o["throughput"][0] for o in out])
    assert S.max() / S.min() < 1.4
    assert 4.0 < T.max() / T.min() < 8.0


def test_drain_by_attrition_matches_residual_life():
    """Close a population to arrivals: mean time to departure equals the stationary residual life."""
    d = DwellLaw((0.2, 0.8), (1800.0, 86400.0))
    rng = np.random.default_rng(0)
    # stationary population: branch k present in proportion q_k H_k
    w = d.q * d.H / (d.q @ d.H)
    k = rng.choice(2, size=200000, p=w)
    life = rng.exponential(d.H[k])
    assert life.mean() == pytest.approx(d.residual_mean(), rel=0.02)


def test_noise_statistics_dt_invariant():
    """The step-averaged noise has the same 10-min block statistics whether simulated at 60 s or 600 s."""
    ns = NoiseSpec(rho_loc=1.0)
    res = {}
    for dt in (60.0, 600.0):
        sp = _spec(peak_trough=1.0, beta=0.0, noise=ns, dt=dt)
        p = DemandPlant(sp, seed=5)
        u = np.array([p.step() and p.u[0] for _ in range(int(40 * DAY / dt))])
        blk = u.reshape(-1, int(600 / dt)).mean(1)
        res[dt] = np.log(blk).std()
    assert res[60.0] == pytest.approx(res[600.0], rel=0.15)


def test_rush_ramp_default_is_the_step_and_ramp_is_a_trapezoid():
    """A 4-tuple rush (or ramp 0) gives the original step; a ramp rises linearly before t0, holds the factor on
    [t0, t1) and falls linearly after t1."""
    from upfsim.demand import ClassSpec, DemandPlant, DemandSpec
    base = dict(classes=[ClassSpec(0, 1000.0, 1.0), ClassSpec(1, 1000.0, 1.0)], loc_types=["business", "residential"],
                noise=None, dt=60.0)
    t0, t1, r = 10 * 3600.0, 12 * 3600.0, 1800.0
    step = DemandPlant(DemandSpec(rushes=(((0,), t0, t1, 2.0),), **base)).D
    step0 = DemandPlant(DemandSpec(rushes=(((0,), t0, t1, 2.0, 0.0),), **base)).D
    ramp = DemandPlant(DemandSpec(rushes=(((0,), t0, t1, 2.0, r),), **base)).D
    none = DemandPlant(DemandSpec(**base)).D
    assert np.array_equal(step, step0)
    tg = np.arange(step.shape[1]) * 60.0
    hold = (tg >= t0) & (tg < t1)
    assert np.allclose(ramp[0, hold], step[0, hold])
    rise = (tg >= t0 - r) & (tg < t0)
    f = ramp[0, rise] / none[0, rise]
    assert np.all(np.diff(f) > 0) and f[0] >= 1.0 and f[-1] < 2.0
    assert np.allclose(ramp[1], none[1])                      # other locality untouched
