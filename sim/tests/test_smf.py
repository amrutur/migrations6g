"""The standard SMF rule and the advisory interface (upfsim.smf)."""
import numpy as np

from upfsim.smf import SMF, Advisory, SMFConfig
from upfsim.world import build4


def _world(**kw):
    return build4(upf_per_site=4, duration_h=2.0, warmup_h=0.5, **kw)


def _region_class(w):
    return next(v for v in range(w.V) if w.elig[np.where(w.vis == v)[0][0]].all())


def test_without_advice_the_smf_is_least_loaded():
    w = _world(); rng = np.random.default_rng(0)
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    view = rng.uniform(30, 70, w.M); on = np.ones(w.M, bool)
    for v in range(w.V):
        c = s.choose(0, v, view, None, on)
        assert np.all(np.diff(view[c]) >= 0)


def test_deficit_tracking_follows_advised_shares_at_equal_load():
    """With a flat view the SMF realises the advised split over many placements."""
    w = _world(); rng = np.random.default_rng(1)
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    v = _region_class(w); on = np.ones(w.M, bool)
    shares = np.zeros((w.V, w.M)); target = np.zeros(w.M); target[[0, 5, 9]] = [0.5, 0.3, 0.2]
    shares[v] = target
    s.apply(Advisory(shares=shares), arr_hat=np.full(w.V, 100.0))
    view = np.full(w.M, 50.0); placed = np.zeros(w.M)
    for _ in range(1000):
        j = int(s.choose(0, v, view, None, on)[0]); s.placed(0, v, j, 1); placed[j] += 1
    assert np.allclose(placed / placed.sum(), target, atol=0.01)


def test_infinite_load_weight_ignores_shares():
    w = _world(); rng = np.random.default_rng(2)
    s = SMF(SMFConfig(v_load=np.inf)); s.reset(w, rng, 1)
    v = _region_class(w); shares = np.zeros((w.V, w.M)); shares[v, 0] = 1.0
    s.apply(Advisory(shares=shares), arr_hat=np.full(w.V, 100.0))
    view = rng.uniform(30, 70, w.M); on = np.ones(w.M, bool)
    assert int(s.choose(0, v, view, None, on)[0]) == int(np.argmin(view))


def test_absolute_headroom_prefers_larger_upfs_and_equals_jsq_when_uniform():
    rng = np.random.default_rng(3); on = None
    w = _world()                                                     # uniform capacities
    a = SMF(SMFConfig(score="absolute_headroom")); a.reset(w, rng, 1)
    j = SMF(SMFConfig()); j.reset(w, rng, 1)
    on = np.ones(w.M, bool); view = rng.uniform(30, 70, w.M)
    for v in range(w.V):
        assert np.array_equal(a.choose(0, v, view, None, on), j.choose(0, v, view, None, on))
    w2 = _world(cap_factor=[1, 2, 1, 1])                             # site 1: 2x UPFs
    a = SMF(SMFConfig(score="absolute_headroom")); a.reset(w2, rng, 1)
    v = _region_class(w2); flat = np.full(w2.M, 50.0); on2 = np.ones(w2.M, bool)
    assert w2.upf_site[int(a.choose(0, v, flat, None, on2)[0])] == 1


def test_site_shares_are_tracked_per_site():
    """Site-level advice (MPC-J) is followed across sites: the realised site split matches the advised one."""
    w = _world(); rng = np.random.default_rng(4)
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    v = _region_class(w); nS = int(w.upf_site.max()) + 1
    ss = np.zeros((w.V, nS)); ss[v, :] = [0.4, 0.3, 0.2, 0.1][:nS]
    s.apply(Advisory(site_shares=ss), arr_hat=np.full(w.V, 100.0))
    on = np.ones(w.M, bool); on[np.where(w.upf_site == 2)[0][0]] = False   # one site-2 UPF not serving
    view = np.full(w.M, 50.0); per_site = np.zeros(nS)
    for _ in range(1000):
        j = int(s.choose(0, v, view, None, on)[0]); s.placed(0, v, j, 1)
        assert on[j]
        per_site[w.upf_site[j]] += 1; view[j] += 0.01
    assert np.allclose(per_site / per_site.sum(), ss[v], atol=0.01)


def test_site_shares_place_on_the_least_loaded_upf_within_the_site():
    """all of a class's share on one site whose UPFs are at [80, 20, 20, 20]: no arrival goes to
    the hot UPF while its peers are cooler (the earlier per-UPF spreading sent every fourth arrival there)."""
    w = _world(); rng = np.random.default_rng(5)
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    v = _region_class(w); nS = int(w.upf_site.max()) + 1
    ss = np.zeros((w.V, nS)); ss[v, 1] = 1.0
    s.apply(Advisory(site_shares=ss), arr_hat=np.full(w.V, 100.0))
    on = np.ones(w.M, bool); js = np.where(w.upf_site == 1)[0][:4]
    view = np.full(w.M, 50.0); view[js] = [80.0, 20.0, 20.0, 20.0]
    for _ in range(400):
        j = int(s.choose(0, v, view, None, on)[0]); s.placed(0, v, j, 1)
        assert w.upf_site[j] == 1
        assert j != js[0] or view[js[1:]].min() >= view[js[0]]
        view[j] += 0.05


def test_keep_previous_advice_when_fields_are_none():
    w = _world(); rng = np.random.default_rng(5)
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    b = np.arange(w.M, dtype=float)
    s.apply(Advisory(bias=b)); s.apply(Advisory()); s.apply(None)
    assert s.bias is b


def test_static_selection_ignores_load():
    w = _world(); s = SMF(SMFConfig(selection="static")); s.reset(w, np.random.default_rng(6), 1)
    v = _region_class(w); on = np.ones(w.M, bool)
    hot = np.full(w.M, 99.0); hot[3] = 0.0
    picks = [int(s.choose(0, v, hot, None, on)[0]) for _ in range(400)]
    assert np.mean(np.array(picks) == 3) < 0.2                      # no preference for the idle UPF
