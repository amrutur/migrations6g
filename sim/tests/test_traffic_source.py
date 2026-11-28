"""Traffic sources, traces and named random streams."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from upfsim import config as C
from upfsim import runner
from upfsim.plant import BurstNoise
from upfsim.streams import STREAMS, stream
from upfsim.traffic_source import SyntheticSource, TraceSource, meta_of, save_trace

sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))
import cases as G  # noqa: E402

SHORT = {"time.warmup_h": 0.5, "time.measure_h": 1.0, "traffic.events.0.window_h": [0.8, 1.2]}


def _job(**ov):
    _, jobs, _ = runner.prepare(G.BASE, {**SHORT, **ov})
    return jobs[0]


def test_streams_depend_only_on_seed_name_and_key():
    a = stream(3, "traffic.arrivals").random(4)
    stream(3, "migration").random(1000)                           # another stream's use changes nothing
    assert np.array_equal(a, stream(3, "traffic.arrivals").random(4))
    assert not np.array_equal(a, stream(4, "traffic.arrivals").random(4))
    assert not np.array_equal(stream(3, "traffic.burst", 0, 1).random(4), stream(3, "traffic.burst", 0, 2).random(4))
    with pytest.raises(KeyError):
        stream(3, "nonsense")
    assert "traffic.burst" in STREAMS


def test_traffic_does_not_depend_on_the_policy_or_the_topology():
    """Same seed: same initial population, arrivals and activity under any topology (the traffic file alone)."""
    w1 = runner.make_world(_job()); w2 = runner.make_world(_job(topology="topology/capped_edge.yaml"))
    a, b = SyntheticSource(w1.traffic, 5), SyntheticSource(w2.traffic, 5)
    assert np.array_equal(a.initial(), b.initial())
    for k in range(50):
        assert np.array_equal(a.activity(k), b.activity(k)) and np.array_equal(a.arrivals(k), b.arrivals(k))


def test_burst_noise_of_a_slot_does_not_depend_on_other_sites():
    """Adding a site (or slots at another site) leaves the burst noise of every existing slot unchanged."""
    small = BurstNoise(7, np.repeat([0, 1], [3, 2]), C=5, block=4)
    big = BurstNoise(7, np.repeat([0, 1, 2], [3, 4, 6]), C=5, block=7)
    s0, b0 = small.initial(), big.initial()
    assert np.array_equal(s0, b0[:, :5])
    for _ in range(20):                                           # different block sizes: same values
        assert np.array_equal(small.next(), big.next()[:, :5])


def test_a_saved_trace_reproduces_the_run(tmp_path):
    job = _job(**{"sweep.policy": ["greedyz@1e-3"]}, topology="topology/capped_edge.yaml")
    t = job["time"]; steps = int(round((t["warmup_h"] + t["measure_h"]) * 3600.0 / t["dt_s"]))
    w = runner.make_world(job)
    path = tmp_path / "t.npz"
    save_trace(SyntheticSource(w.traffic, 1), path, steps, dict(meta_of(job), seed=1))
    direct = runner.run_job(job)
    traced = runner.run_job({**job, "traffic": {**job["traffic"], "trace": str(path)}})
    skip = G.SKIP | {"config_digest"}
    assert {k: v for k, v in direct.items() if k not in skip} == {k: v for k, v in traced.items() if k not in skip}
    assert path.stat().st_size < 2e6


def test_a_trace_must_match_the_run(tmp_path):
    job = _job(); w = runner.make_world(job)
    path = tmp_path / "t.npz"
    save_trace(SyntheticSource(w.traffic, 1), path, 10, dict(meta_of(job), seed=1))
    with pytest.raises(ValueError):                               # too short for the run
        runner.make_source({**job, "traffic": {**job["traffic"], "trace": str(path)}}, 1)
    other = _job(**{"traffic.profile.beta": 0.2})
    with pytest.raises(ValueError):                               # made from another traffic section
        TraceSource(path, meta_check=meta_of(other))


def test_trace_command_and_config_key(tmp_path):
    from upfsim.cli import main
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"base": G.BASE, "time": {"warmup_h": 0.2, "measure_h": 0.3},
                                   "traffic": {"events": {0: {"window_h": [0.3, 0.4]}}}}))
    assert main(["trace", str(cfg), "--seed", "2", "--out", str(tmp_path / "x.npz")]) == 0
    z = np.load(tmp_path / "x.npz")
    meta = json.loads(str(z["meta"]))
    assert meta["seed"] == 2 and meta["steps"] == 180 and z["arrivals"].shape[0] == 180
    c2 = C.load(cfg, {"traffic.trace": "x.npz"})                   # relative to the config
    assert runner.make_source(C.expand(c2)[0], 2) is not None


def test_session_records_import(tmp_path):
    """Records -> a trace the simulator runs on: arrivals in their step, branches by duration, heaviness mix by
    volume rank, sessions active at t = 0 as the initial population."""
    from upfsim.cli import main
    rng = np.random.default_rng(3)
    names = ["internet", "iot", "short", "voice", "xr", "enterprise"]
    rows = ["arrival_s,locality,session_type,duration_s,volume"]
    n = 20000
    for _ in range(n):
        a = rng.uniform(-3600, 3 * 3600); d = rng.choice([rng.exponential(1800), rng.exponential(86400)])
        rows.append(f"{a:.1f},l{rng.integers(4)},{names[rng.integers(6)]},{d:.1f},{rng.lognormal(0, 1) * d:.3f}")
    (tmp_path / "s.csv").write_text("\n".join(rows) + "\n")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"base": G.BASE, "time": {"warmup_h": 0.5, "measure_h": 1.0},
                                   "traffic": {"events": {0: {"window_h": [0.8, 1.2]}}}}))
    assert main(["import-sessions", str(cfg), str(tmp_path / "s.csv"), "--seed", "2", "--out", str(tmp_path / "t.npz")]) == 0
    z = np.load(tmp_path / "t.npz")
    assert z["arrivals"].shape == (540, 24, 4, 2) and z["initial"].sum() > 0
    mix = z["arrivals"].sum((0, 1, 3)) / z["arrivals"].sum()
    assert np.allclose(mix, [0.5, 0.4, 0.09, 0.01], atol=0.03)
    c = C.load(cfg, {"traffic.trace": str(tmp_path / "t.npz")})
    row = runner.run_job(C.expand(c)[0])
    assert "error" not in row, row.get("tb")
    with pytest.raises(KeyError):
        (tmp_path / "bad.csv").write_text("arrival_s,locality,session_type,duration_s,volume\n1,lx,internet,5,1\n")
        main(["import-sessions", str(cfg), str(tmp_path / "bad.csv"), "--out", str(tmp_path / "b.npz")])
