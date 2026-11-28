"""The standard SMF rule and the advisory interface (upfsim.smf)."""
import numpy as np

from upfsim.decisions import PlacementAdvice
from upfsim.smf import SMF, SMFConfig
from upfsim.world import build_scenario


def _world(**kw):
    return build_scenario(upf_per_site=4, duration_h=2.0, warmup_h=0.5, **kw)


def _region_class(w):
    return next(v for v in range(w.V) if w.elig[np.where(w.bundle == v)[0][0]].all())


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
    s.apply(PlacementAdvice(upf_weights=shares), arr_hat=np.full(w.V, 100.0))
    view = np.full(w.M, 50.0); placed = np.zeros(w.M)
    for _ in range(1000):
        j = int(s.choose(0, v, view, None, on)[0]); s.placed(0, v, j, 1); placed[j] += 1
    assert np.allclose(placed / placed.sum(), target, atol=0.01)


def test_infinite_load_weight_ignores_shares():
    w = _world(); rng = np.random.default_rng(2)
    s = SMF(SMFConfig(v_load=np.inf)); s.reset(w, rng, 1)
    v = _region_class(w); shares = np.zeros((w.V, w.M)); shares[v, 0] = 1.0
    s.apply(PlacementAdvice(upf_weights=shares), arr_hat=np.full(w.V, 100.0))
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
    s.apply(PlacementAdvice(site_weights=ss), arr_hat=np.full(w.V, 100.0))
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
    s.apply(PlacementAdvice(site_weights=ss), arr_hat=np.full(w.V, 100.0))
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
    s.apply(PlacementAdvice(load_bias=b)); s.apply(PlacementAdvice()); s.apply(None)
    assert s.bias is b


def test_static_selection_ignores_load():
    w = _world(); s = SMF(SMFConfig(selection="static")); s.reset(w, np.random.default_rng(6), 1)
    v = _region_class(w); on = np.ones(w.M, bool)
    hot = np.full(w.M, 99.0); hot[3] = 0.0
    picks = [int(s.choose(0, v, hot, None, on)[0]) for _ in range(400)]
    assert np.mean(np.array(picks) == 3) < 0.2                      # no preference for the idle UPF


def test_site_slot_score_ranks_sites_by_load_per_usable_slot():
    """score="site_slot": a site with few usable slots is fuller than its serving UPFs' loads show. With the same
    load on every serving UPF, the capped site (2 of its 4 slots usable) is the last choice; with no cap and no
    difference between the sites the rule is least-loaded."""
    from upfsim.registry import make_policy
    w = _world(site_slots=[2, 4, 4, 4]); rng = np.random.default_rng(5)
    s = SMF(SMFConfig(score="site_slot")); s.reset(w, rng, 1)
    assert s.slots.tolist() == [2, 4, 4, 4]
    v = _region_class(w); on = np.zeros(w.M, bool)
    for site in range(4):
        on[np.where(w.upf_site == site)[0][:2]] = True               # two UPFs serve at every site
    view = np.where(on, 40.0, 0.0); view[np.where(w.upf_site == 0)[0][0]] = 35.0     # the capped site has the least loaded UPF
    order = s.choose(0, v, view, None, on)
    assert w.upf_site[order[0]] != 0 and (w.upf_site[order[-2:]] == 0).all()        # 37.5 per slot against 20
    assert w.upf_site[int(SMF_plain(w, rng).choose(0, v, view, None, on)[0])] == 0  # least-loaded picks it
    u = _world(); t = SMF(SMFConfig(score="site_slot")); t.reset(u, rng, 1)
    flat_on = np.ones(u.M, bool); x = np.full(u.M, 50.0); x[5] = 10.0
    assert int(t.choose(0, _region_class(u), x, None, flat_on)[0]) == 5
    p = make_policy("slot_jsq-rate300")
    assert p.smf.score == "site_slot" and p.smf.view == "rate" and p.name.startswith("slot_")


def SMF_plain(w, rng):
    s = SMF(SMFConfig()); s.reset(w, rng, 1)
    return s
