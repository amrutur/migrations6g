"""Translate the v4 command-line flags (studies/joint_frontier.py, cluster/specs/*.spec lines) into a config dict.

The translation reproduces v4 behaviour: information.mode = oracle, and JWQ executed by weighted random selection
(key jwq-wr). Not reproducible: v4's MPC-J site draw (v5 executes MPC-J's site shares by the standard SMF rule). Use it to rerun or convert old specs:
    upfsim from-spec cluster/specs/paper2_v4_tier1.spec --dir sim/configs/paper2/v4
"""
from __future__ import annotations

import argparse
import shlex


def parser():
    p = argparse.ArgumentParser(prog="joint_frontier")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--targets", type=float, nargs="+", default=[40.0, 44.0, 48.0, 52.0])
    p.add_argument("--spinup", type=float, nargs="+", default=[120.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--ctrl", nargs="+", default=["reactive", "reactive+m", "hpa", "hpa+m", "mpc-even", "mpc-dist",
                                                  "mpc-dist+m"])
    p.add_argument("--model", choices=["fit", "cal"], default="fit")
    p.add_argument("--warmup-h", type=float, default=30.0)
    p.add_argument("--measure-h", type=float, default=48.0)
    p.add_argument("--rush-h", type=float, nargs=2, default=[38.0, 40.0])
    p.add_argument("--rush-ramp-min", type=float, default=0.0)
    p.add_argument("--policy", nargs="+", default=["jsq"])
    p.add_argument("--smf", type=int, default=1)
    p.add_argument("--tau", type=float, default=0.0)
    p.add_argument("--site-slots", type=int, nargs="+")
    p.add_argument("--cap-factor", type=float, nargs="+")
    p.add_argument("--dwell", type=float, nargs=3)
    p.add_argument("--qos-thr", type=float, default=85.0)
    p.add_argument("--life", choices=["default", "standards"], default="default")
    p.add_argument("--mu", type=float, default=None)
    p.add_argument("--drain-min", type=float, default=None)
    p.add_argument("--no-fill", action="store_true")
    p.add_argument("--evac-release", action="store_true")
    p.add_argument("--evac-scope", choices=["any", "site_first", "site_only"], default=None)
    p.add_argument("--out", default="docs/figures/data/joint_frontier.json")
    return p


def to_config(argv) -> tuple[dict, str, int]:
    """v4 flags -> (config data, output path, workers)."""
    if isinstance(argv, str):
        argv = shlex.split(argv)
    a = parser().parse_args(argv)
    name = a.out.rsplit("/", 1)[-1].removesuffix(".json")
    cfg = dict(name=name, output=a.out, seeds=a.seeds,
               sweep=dict(policy=["jwq-wr" if p == "jwq" else p for p in a.policy], controller=a.ctrl,
                          target=a.targets, spinup_s=a.spinup),
               time=dict(warmup_h=a.warmup_h, measure_h=a.measure_h),
               rush=dict(window_h=a.rush_h, ramp_min=a.rush_ramp_min),
               information=dict(mode="oracle", usage_report_delay_s=0, smf=a.smf, report_period_s=a.tau),
               controllers=dict(model=a.model), measure=dict(qos_threshold=a.qos_thr),
               planners=dict(twotier=dict(survivor_bound=False, v0_floor="eps")),
               lifecycle=dict(preset=a.life))
    world = {}
    if a.site_slots:
        world["site_slots"] = a.site_slots
    if a.cap_factor:
        world["cap_factor"] = a.cap_factor
    if a.dwell:
        world["dwell"] = a.dwell
    if world:
        cfg["world"] = world
    lc = cfg["lifecycle"]
    if a.mu:
        lc["mu"] = a.mu
    if a.drain_min is not None:
        lc["drain_min"] = a.drain_min
    if a.no_fill:
        lc["fill_assist"] = False
    if a.evac_release:
        lc["evac_release"] = True
    if a.evac_scope:
        lc["evac_scope"] = a.evac_scope
    return cfg, a.out, a.workers


def spec_lines(path):
    """Non-comment, non-empty lines of a v4 spec file."""
    return [l.strip() for l in open(path) if l.strip() and not l.strip().startswith("#")]
