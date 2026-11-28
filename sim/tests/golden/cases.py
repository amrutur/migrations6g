"""The golden set: short runs whose result rows are stored in golden.json and must not change.

A refactoring stage that only moves code must leave every row bit-identical. A stage that changes the model or the
random streams regenerates the file on purpose (`python tests/golden/run.py --write`) and says so in its commit.
Each case is (name, overrides of base.yaml). Together they exercise every policy family, both information modes,
the lifecycle presets and the site set-ups (capped, mixed capacity, ring topology).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = str(HERE / "base.yaml")
GOLDEN = HERE / "golden.json"

CAPPED = {"topology": "topology/capped_edge.yaml", "measure.qos_threshold": 60.0}

# Two rings of four sites with the gateways linked; the sites of a ring peak together, the rings 8 h apart.
# The movable session types (internet, iot, short, voice) may go two hops: 1 + 2 x 5 ms = 11 ms <= 12.
RINGS = {"topology": "topology/ring_of_rings.yaml", "traffic.total_sessions": 1600000,
         "traffic.localities": [dict(name=f"l{i}", type="business", weight=w, peak_shift_h=8 * (i // 4))
                                for i, w in enumerate([1.6, 1.2, 1.0, 1.2, 0.8, 0.6, 0.8, 0.8])],
         **{f"traffic.session_types.{i}.max_latency_ms": 12 for i in range(4)}, "measure.qos_threshold": 60.0}


def P(policy, controller="reactive", **ov):
    return {"sweep.policy": [policy], "sweep.controller": [controller], **ov}


CASES = {
    "jsq_react": P("jsq"),
    "jsq_react_seed2": {**P("jsq"), "seeds": [2]},
    "jsqr_hpa": P("jsq-rate300", "hpa"),
    "p2cs_react": P("p2c-ewma300"),
    "jwq_react": P("jwq"),
    "jsqrisk_react": P("jsq-risk-rate300"),
    "twotier_react": P("twotier"),
    "greedyz_capped": {**P("greedyz@1e-3"), **CAPPED},
    "twotier_m_sparse_capped": {**P("twotier@1e-3"), **CAPPED, "planners.twotier.sparse": True},
    "jsq_mpce_cal": {**P("jsq", "mpc-even"), "controllers.model": "cal"},
    "jsqr_mpcd_fit": {**P("jsq-rate300", "mpc-dist"), "time.warmup_h": 26, "traffic.events.0.window_h": [27.5, 28.5]},
    "joint_mpc_cal": {**P("jsq", "joint-mpc"), "controllers.model": "cal"},
    "jsq_react_standards": {**P("jsq"), "lifecycle.preset": "standards"},
    "jsq_react_oracle_info": {**P("jsq"), "information.mode": "oracle"},
    "jsqcap_mixed": {**P("jsq-cap-rate300"), "topology.capacity.factor": [1, 2, 1, 1]},
    "jsq_react_stale": {**P("jsq"), "information.smf": 4, "information.report_period_s": 60},
    "jsq_slow15": P("jsq", "reactive-slow@15"),
    "greedyz_rings": {**P("greedyz@1e-3"), **RINGS},
}

SKIP = {"wall", "git", "upfsim", "config", "config_digest"}     # fields that may differ between identical runs


def run(name):
    from upfsim import runner
    _, jobs, _ = runner.prepare(BASE, dict(CASES[name]))
    assert len(jobs) == 1, name
    row = runner.run_job(jobs[0])
    assert "error" not in row, (name, row.get("error"), row.get("tb"))
    return clean(row)


def clean(row):
    import json
    return json.loads(json.dumps({k: v for k, v in row.items() if k not in SKIP}, default=runner_default, sort_keys=True))


def runner_default(x):
    from upfsim import runner
    return runner._json_default(x)
