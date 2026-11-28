"""The sparse TWO-TIER formulation (planners.twotier.sparse) solves the same LP/QP as the dense one.

On identical states, both forms must reach the same Stage A optimum (tau*) and Stage B objective and move the
same number of sessions. The planned shares themselves may differ: Stage B penalises only per-UPF mean load, so
splits with equal mean load tie, and the solver picks any of them.
"""
import copy
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

import upfsim.placement as P
from upfsim import runner

sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))
import cases as G  # noqa: E402  (two rings of four sites: G.RINGS)


@pytest.mark.parametrize("policy", ["twotier@3e-3", "twotier-h4@3e-3"])
def test_sparse_matches_dense(policy, monkeypatch):
    _, jobs, _ = runner.prepare(G.BASE, {**G.RINGS, "sweep.target": [48], "sweep.policy": [policy], "time.warmup_h": 0.25,
                                         "time.measure_h": 0.1, "traffic.events.0.window_h": [0.2, 0.3]}, seeds=[1])
    orig, real_solve, log, vals = P.TwoTierPlanner.plan_inplace, cp.Problem.solve, [], []

    def solve(self, *a, **k):
        r = real_solve(self, *a, **k); vals.append(self.value); return r

    def both(self, obs, n):
        out = []
        for sparse in (False, True):
            q = copy.copy(self); q.sparse = sparse; q.tw = self.tw.copy(); vals.clear()
            moved = orig(q, obs, n.copy()); out.append((vals[0], vals[-1], moved))
        log.append(out)
        return orig(self, obs, n)

    monkeypatch.setattr(cp.Problem, "solve", solve)
    monkeypatch.setattr(P.TwoTierPlanner, "plan_inplace", both)
    runner.run_job(jobs[0])
    assert len(log) >= 10
    for (ta, ob, md), (ts, os_, ms) in log:
        assert ts == pytest.approx(ta, abs=1e-5)
        assert os_ == pytest.approx(ob, rel=1e-4, abs=1e-8)
        assert abs(ms - md) <= max(2, 1e-3 * md)          # integer rounding of the same fractional plan
