"""Receding-horizon instance-count program used by MPC-E (copied from teopt.upf_opt.control.{scaleout,mpc} so the
simulator has no dependency on teopt; the teopt originals are unchanged)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import solvelog


@dataclass
class ScalingConfig:
    s_cap: float                     # per-UPF session capacity (normaliser)
    t_cap: float                     # per-UPF throughput capacity
    m0: int = 2
    m_max: int = 12
    threshold: float = 60.0          # High-Stress line
    target: float = 50.0             # scale so balanced UpfOI sits at/under this
    latency: int = 6                 # epochs for a new instance to become available
    w_sess: float = 0.4
    w_thr: float = 0.6


def balanced_upfoi(s_tot, t_tot, m, cfg: ScalingConfig) -> float:
    """UpfOI when total demand is balanced across m identical UPFs."""
    m = max(int(m), 1)
    return 100.0 * (cfg.w_sess * (s_tot / m) / cfg.s_cap
                    + cfg.w_thr * (t_tot / m) / cfg.t_cap)


def m_needed(s_tot, t_tot, cfg: ScalingConfig) -> int:
    """Smallest m keeping the balanced UpfOI at/under the target."""
    for m in range(1, cfg.m_max + 1):
        if balanced_upfoi(s_tot, t_tot, m, cfg) <= cfg.target:
            return m
    return cfg.m_max


def _base_traj(m_avail: int, pending: list[int], k: int, H: int) -> np.ndarray:
    """Guaranteed availability over steps 0..H if no *new* request is issued this epoch:
    current M plus already-pending spin-ups that will have landed by absolute epoch k+j."""
    base = np.full(H + 1, float(m_avail))
    for j in range(1, H + 1):
        base[j] = m_avail + sum(1 for p in pending if p <= k + j)
    return base


def plan_mpc(K: np.ndarray, base: np.ndarray, m_avail: int, L: int, cfg: ScalingConfig,
             *, lam_inst: float, lam_switch: float, w_over: float,
             burst_kappa: float = 0.0, z: float = 0.0, drop_rounding: str = "round",
             dur: np.ndarray | None = None) -> tuple[int, int]:
    """Solve the one-epoch receding-horizon program and return (request_now, drop_now).

    ``K[j]`` is the demand-cost coefficient so balanced UpfOI at availability ``a`` is
    ``K[j] / a`` (K[0] = current, K[1..H] = forecast). ``base`` is `_base_traj`. Overload is
    referenced to ``cfg.target`` (the operating point the greedy rule also sizes to), so the
    only structural difference from greedy is the trajectory view + the switching term.

    Burst margin (optional): with within-epoch burstiness, per-instance load variance is ~ kappa * (K / a)
    (independent sessions split evenly over a instances), so the risk-aware overload uses
    K/a + z * sqrt(kappa * K) * a^(-1/2) -- still convex; this is what rewards statistical multiplexing.

    ``dur`` (optional, length H + 1): duration of each step in epochs (move-blocking). Overload and instance
    terms are weighted by it; switching is charged once per change. Default all ones (uniform steps). A coarse
    tail beyond the fine horizon lets a scale-in's saving be seen for as long as it persists, instead of being
    truncated at the horizon (for a coarse block, pass K = the block's worst demand).
    """
    import cvxpy as cp

    H = len(K) - 1
    a = cp.Variable(H + 1)
    cons = [a[0] == m_avail, a >= cfg.m0, a <= cfg.m_max]
    for j in range(1, H + 1):
        if j < L:                                   # a new request cannot land before L
            cons.append(a[j] <= base[j])
    Kv = np.asarray(K, float)
    load = cp.multiply(Kv, cp.inv_pos(a))
    if burst_kappa > 0 and z > 0:
        load = load + z * cp.multiply(np.sqrt(burst_kappa * np.maximum(Kv, 0.0)), cp.power(a, -0.5))
    d = np.ones(H + 1) if dur is None else np.asarray(dur, float)
    overload = cp.sum(cp.multiply(d, cp.pos(load - cfg.target)))
    cost = (w_over * overload
            + lam_inst * cp.sum(cp.multiply(d[1:], a[1:]))
            + lam_switch * cp.sum(cp.abs(cp.diff(a))))
    prob = cp.Problem(cp.Minimize(cost), cons)
    solvelog.note("mpce_solves")
    try:
        prob.solve(solver="CLARABEL")
    except Exception:
        solvelog.note("mpce_scs_fallbacks")
        prob.solve(solver="SCS")
    av = a.value
    if av is None:
        solvelog.note("mpce_failures")                 # no change this epoch
        return 0, 0
    r = min(L, H)                                   # first step a new request can affect
    request = max(0, int(np.ceil(av[r] - 1e-6)) - int(base[r]))
    # drop_rounding: "round" (historical; asymmetric with the ceil used for requests, so a continuous optimum
    # between two integers alternates request/drop every few epochs) or "ceil" (consistent: drop only if the
    # optimum fits in fewer instances).
    keep = int(np.ceil(av[1] - 1e-6)) if drop_rounding == "ceil" else int(round(av[1]))
    drop = max(0, m_avail - keep) if H >= 1 else 0
    return request, drop
