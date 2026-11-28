"""Site topology options of the world: adjacency-based eligibility and per-site peak shift."""
import numpy as np
import pytest

from upfsim.world import build_scenario

W8 = [1.6, 1.2, 1.0, 1.2, 0.8, 0.6, 0.8, 0.8]


def ring_of_rings(k=2, m=4, hops=2):
    n = k * m; link = np.zeros((n, n), int)
    for r in range(k):
        for i in range(m):
            a, b = r * m + i, r * m + (i + 1) % m
            link[a, b] = link[b, a] = 1
        ga, gb = r * m + m - 1, ((r + 1) % k) * m + m - 1
        if ga != gb:
            link[ga, gb] = link[gb, ga] = 1
    reach = np.eye(n, dtype=int)
    for _ in range(hops):
        reach = ((reach + reach @ link) > 0).astype(int)
    return reach


def test_defaults_are_unchanged_by_the_new_options():
    a = build_scenario(); b = build_scenario(adjacency=None, peak_shift_h=None)
    assert np.array_equal(a.elig, b.elig) and np.array_equal(a.prof.D, b.prof.D)


def test_adjacency_sets_region_and_neigh_eligibility():
    adj = ring_of_rings()
    w = build_scenario(site_weights=W8, site_types=("business",) * 8, upf_per_site=3, adjacency=adj.tolist())
    kinds = ["region", "region", "region", "neigh", "edge", "pinned"]          # the default classes, in order
    for c in range(w.C):
        v = int(w.bundle[c]); s = int(w.locality[c]); kind = kinds[v % 6]
        sites = set(w.upf_site[w.elig[c]].tolist())
        want = set(np.nonzero(adj[s])[0].tolist()) if kind in ("region", "neigh") else {s}
        assert sites == want, (c, kind, s)
    assert set(np.nonzero(adj[0])[0]) == {0, 1, 2, 3, 7}                       # own ring, and the other gateway
    assert set(np.nonzero(adj[1])[0]) == {0, 1, 2, 3}                          # two hops do not leave the ring


def test_adjacency_shape_is_checked():
    with pytest.raises(ValueError):
        build_scenario(adjacency=np.ones((3, 3), int).tolist())
    with pytest.raises(ValueError):
        build_scenario(peak_shift_h=[0, 8])


def test_peak_shift_moves_the_daily_peak():
    w = build_scenario(site_weights=[1, 1], site_types=("business", "business"), peak_shift_h=[0, 8], surge=None)
    D = w.prof.D[:, :1440]
    lag = (int(np.argmax(D[1])) - int(np.argmax(D[0]))) % 1440
    assert lag == 8 * 60
    assert np.allclose(np.roll(D[0], 8 * 60), D[1])
