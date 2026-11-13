"""Paired equal-cost estimands (upfsim.analysis.frontier)."""
import numpy as np

from upfsim.analysis import frontier as F


def _rows():
    """Two policies, 4 seeds, targets 44/48/52; B = A + 1 p99 at the same instance-hours, plus seed noise."""
    rows = []
    rng = np.random.default_rng(0)
    for s in range(1, 5):
        shift = rng.normal(0, 20)
        for T in (44.0, 48.0, 52.0):
            x = 1000 - 10 * (T - 48) + shift
            for pol, add in (("a", 0.0), ("b", 1.0)):
                rows.append(dict(policy_key=pol, ctrl_key="c", seed=s, target=T, inst_h=x, p99=T + add, peak=70.0,
                                 qos_viol=0.0, mig_per_sess_day={"fill": 1.0}, mig_x_per_sess_day={}, n_scale_in=5))
    return rows


def test_per_seed_estimand_recovers_a_constant_offset_with_a_tight_interval():
    r = F.paired(_rows(), ("a", "c"), ("b", "c"))
    assert r["n"] == 4 and abs(r["d"] - 1.0) < 1e-9 and r["verdict"] == "equivalent"


def test_no_overlap_is_reported_not_extrapolated():
    rows = _rows()
    for x in rows:
        if x["policy_key"] == "b":
            x["inst_h"] -= 500                       # b's whole cost range lies below a's
    assert F.paired(rows, ("a", "c"), ("b", "c"))["verdict"] == "no overlap"


def test_interpolation_check_is_zero_on_linear_curves():
    assert F.interpolation_check(_rows(), ("a", "c"))["mae"] < 1e-9
