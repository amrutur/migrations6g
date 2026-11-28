"""Tests of the paper2 analysis code that left the package: the offline bound and the parameter
table. Run with:  PYTHONPATH=sim/src pytest docs/analysis/paper2"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upfsim.api import build_scenario as build4  # noqa: E402,F401


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data))
    return p


# ---- offline bound (bound.py) ----
def _bound_world():
    from types import SimpleNamespace
    from upfsim.api import SITES, TYPES
    return SimpleNamespace(V=SITES * len(TYPES), dt=10.0), len(TYPES)


def test_bound_constant_demand_is_fluid_area():
    from bound import solve_bound
    w, nt = _bound_world()
    D = np.zeros((360, w.V)); D[:, 0] = 480.0                 # one region class, 1 h at 480 UpfOI-units
    r = solve_bound(w, D, theta=48.0)
    assert r["inst_h"] == pytest.approx(10.0, rel=1e-6) and r["overload_steps"] == 0.0


def test_bound_spinup_forces_early_power():
    from bound import solve_bound
    w, nt = _bound_world()
    D = np.zeros((360, w.V)); D[:, 0] = 192.0; D[180:, 0] = 480.0   # step 4 -> 10 instances at 30 min
    r0 = solve_bound(w, D, theta=48.0, spinup=0.0)
    r2 = solve_bound(w, D, theta=48.0, spinup=120.0)
    assert r0["inst_h"] == pytest.approx(7.0, rel=1e-6)
    assert r2["inst_h"] == pytest.approx(7.0 + 2 * 6 / 60, rel=1e-6)  # 6 extra instances powered 2 epochs early


def test_bound_local_class_cannot_pool():
    """A pinned (single-site) class above the slot capacity of its site shows up as unavoidable overload."""
    from bound import solve_bound
    w, nt = _bound_world()
    ti = [t[6] for t in __import__("upfsim.constants", fromlist=["TYPES"]).TYPES].index("pinned")
    D = np.zeros((60, w.V)); D[:, ti] = 48.0 * 20                 # needs 20 instances at site 0; slots = 16
    r = solve_bound(w, D, theta=48.0)
    assert r["overload_steps"] == 1.0


def test_integer_bound_rounds_up():
    """Demand needing 10.5 instances: fluid bound 10.5 per epoch, integer bound 11."""
    from bound import integer_bound, solve_bound
    w, nt = _bound_world()
    D = np.zeros((60, w.V)); D[:, 0] = 48.0 * 10.5
    f = solve_bound(w, D, theta=48.0)
    i = integer_bound(w, D, theta=48.0)
    assert f["inst_h"] == pytest.approx(10.5 / 6, rel=1e-6)
    assert i["inst_h"] == pytest.approx(11 / 6, rel=1e-6)
    D[30:, 0] = 48.0 * 4.2                                    # step down: spin-up does not delay a scale-in
    i2 = integer_bound(w, D, theta=48.0)
    assert i2["inst_h"] == pytest.approx((5 * 11 + 5 * 5) / 60, rel=1e-6)



def test_parameter_table_lists_base_values_and_variations(tmp_path):
    from params_table import table
    base = _write(tmp_path, "base.yaml", {"seeds": [1, 2]})
    var = _write(tmp_path, "capped.yaml", {"label": "capped edge site", "topology": {"sites": {0: {"slots": 8}}}})
    out = table(base, [var], fmt="md")
    assert "| $w_s$, $w_t$ | UpfOI weights | $0.4$, $0.6$ |" in out
    assert "capped edge site: [8, 16, 16, 16]" in out




# ---- v6.2: the capped-site numbers quoted in the paper (Sec. VII-D) ----
def test_v62_capped_site_numbers_quoted_in_the_paper():
    import v6
    C = v6.v62_cells()
    if not C:
        pytest.skip("v6.2 results not present")
    near = lambda got, m, h: (round(got[0], 1), round(got[1], 1)) == (m, h)
    assert near(v6.v62_diff(C, "slot", "JSQ-R", "p99"), -10.7, 2.7)
    assert near(v6.v62_diff(C, "gm1", "JSQ-R", "p99"), -7.9, 0.8)
    assert near(v6.v62_diff(C, "slot_gm1", "JSQ-R", "p99"), -12.3, 1.9)
    assert near(v6.v62_diff(C, "slot_so", "JSQ-R", "p99"), -13.7, 2.1)
    m, h, n = v6.v62_diff(C, "tt3", "gm1", "p99")              # LP against greedy migration: not equivalent
    assert n == 10 and near((m, h), 0.8, 1.9) and abs(m) + h > 2
    m, h, _ = v6.v62_diff(C, "slot_gm1", "slot", "p99")        # migration added to JSQ-SLOT: p99 unresolved
    assert abs(m) < h
