"""YAML configs (upfsim.config) and the runner (upfsim.runner)."""
import json

import pytest
import yaml

from upfsim import config as C
from upfsim import legacy, runner
from upfsim.registry import PLACE, make_controller, make_policy


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data))
    return p


def test_defaults_resolve_and_count_jobs(tmp_path):
    cfg = C.load(_write(tmp_path, "a.yaml", {"name": "a"}))
    assert cfg["information"]["mode"] == "report" and cfg["lifecycle"]["evac_scope"] == "site_first"
    assert len(C.expand(cfg)) == 1 * 1 * 4 * 1 * 3


def test_unknown_keys_are_rejected(tmp_path):
    with pytest.raises(KeyError):
        C.load(_write(tmp_path, "b.yaml", {"world": {"slot_per_site": 8}}))
    with pytest.raises(KeyError):
        C.load(_write(tmp_path, "c.yaml", {"sweep": {"world.nonsense": [1]}}))


def test_base_inheritance_and_overrides(tmp_path):
    _write(tmp_path, "base.yaml", {"seeds": [1, 2], "world": {"site_slots": [8, 16, 16, 16]}})
    p = _write(tmp_path, "child.yaml", {"base": "base.yaml", "name": "child", "world": {"util": 0.5}})
    cfg = C.load(p, overrides={"information.obs_err": 0.05})
    assert cfg["seeds"] == [1, 2] and cfg["world"]["site_slots"] == [8, 16, 16, 16] and cfg["world"]["util"] == 0.5
    assert cfg["information"]["obs_err"] == 0.05 and "world.util" in cfg["_explicit"]


def test_standards_preset_unless_explicit(tmp_path):
    cfg = C.load(_write(tmp_path, "s.yaml", {"lifecycle": {"preset": "standards"}}))
    assert cfg["lifecycle"]["fill_assist"] is False and cfg["lifecycle"]["drain_min"] == 60.0
    cfg = C.load(_write(tmp_path, "s2.yaml", {"lifecycle": {"preset": "standards", "drain_min": 30}}))
    assert cfg["lifecycle"]["drain_min"] == 30 and cfg["lifecycle"]["evac_release"] is True


def test_dotted_sweeps_set_the_parameter(tmp_path):
    cfg = C.load(_write(tmp_path, "d.yaml", {"seeds": [1], "sweep": {"target": [48],
                                                                     "information.usage_report_delay_s": [0, 900]}}))
    jobs = C.expand(cfg)
    assert [j["information"]["usage_report_delay_s"] for j in jobs] == [0, 900]


def test_every_registered_key_builds():
    for k in list(PLACE) + ["greedy@5e-4", "greedyr@1e-2", "greedyz@1e-2", "greedy-raw@5e-4", "twotier@1e-2",
                            "twotier-site@1e-2", "twotier-x10@1e-2"]:
        assert make_policy(k).smf is not None
    for k in ["reactive", "hpa", "mpc-even", "mpc-dist", "mpc-dist@0.5", "ratchet", "reactive-slow@180"]:
        assert make_controller(k, 48.0, 120.0, None, 16) is not None
    with pytest.raises(KeyError):
        make_policy("nope")


def test_legacy_flags_translate_to_oracle_config():
    cfg, out, workers = legacy.to_config("--model cal --ctrl reactive --policy jsq-rate300 --site-slots 8 16 16 16 "
                                         "--evac-scope any --seeds 1 2 --out x/y.json")
    c = C.load(data=cfg)
    assert c["information"]["mode"] == "oracle" and c["controllers"]["model"] == "cal"
    assert c["world"]["site_slots"] == [8, 16, 16, 16] and c["lifecycle"]["evac_scope"] == "any" and out == "x/y.json"


def test_runner_writes_rows_with_provenance(tmp_path):
    p = _write(tmp_path, "r.yaml", {"name": "r", "seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0},
                                    "rush": {"window_h": [0.8, 1.0]},
                                    "sweep": {"policy": ["jsq", "twotier"], "target": [48]}})
    out = str(tmp_path / "r.json")
    res = runner.run_batch([runner.prepare(p, out=out)], workers=2, log=lambda m: None)
    rows = json.load(open(out))
    assert len(rows) == 2 and not any("error" in r for r in rows) and out in res
    for r in rows:
        assert r["config"] == "r" and len(r["config_digest"]) == 12 and r["obs_mode"] == "report"
        assert r["policy_key"] in ("jsq", "twotier") and r["inst_h"] > 0


def test_world_from_defaults_equals_code_defaults(tmp_path):
    """Moving the parameters into defaults.yaml changed no value: the world the runner builds equals build4's."""
    import numpy as np
    from upfsim.world import build4
    cfg = C.expand(C.load(_write(tmp_path, "w.yaml", {"seeds": [1], "sweep": {"target": [48]}})))[0]
    a = runner.make_world(cfg)
    b = build4(duration_h=78.0, warmup_h=30.0, dt=10.0, upf_per_site=16, surge_h=(38.0, 40.0))
    for k in ("s_cap", "t_cap", "elig", "vis", "site", "critical", "hfac", "m0", "s0", "tcorr", "upf_site", "site_slots"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert (a.w_s, a.w_t) == (b.w_s, b.w_t) == (0.4, 0.6)
    assert a.spec.noise == b.spec.noise and np.array_equal(a.spec.heaviness.h, b.spec.heaviness.h)


def test_controller_and_planner_defaults_match_constructors(tmp_path):
    """The registry built from the config's planners/controllers sections equals the constructors' defaults."""
    from upfsim.count import MPCDist
    from upfsim.registry import make_controller, make_policy
    cfg = C.load(_write(tmp_path, "p.yaml", {}))
    a = make_controller("mpc-dist", 48.0, 120.0, None, 16, cfg["controllers"])
    b = MPCDist(48.0, spinup=120.0, margin_q=None, slots=16, lam_mig=0.2, model=None)
    for k in ("H", "w_over", "lam_inst", "lam_switch", "lam_mig", "tail_h", "block_min", "L"):
        assert getattr(a, k) == getattr(b, k), k
    t = make_policy("twotier@1e-2", cfg["planners"]).planner
    assert (t.Vpen, t.z, t.lam_churn, t.delta, t.eps, t.mig) == (1.0, 2.33, 0.2, 0.5, 0.05, 0.01)


def test_parameter_table_lists_base_values_and_variations(tmp_path):
    from upfsim.analysis.params_table import table
    base = _write(tmp_path, "base.yaml", {"seeds": [1, 2]})
    var = _write(tmp_path, "capped.yaml", {"label": "capped edge site", "world": {"site_slots": [8, 16, 16, 16]}})
    out = table(base, [var], fmt="md")
    assert "| $w_s$, $w_t$ | UpfOI weights | $0.4$, $0.6$ |" in out
    assert "capped edge site: [8, 16, 16, 16]" in out


# ---- ------------------------------------------------------------------------------------
def test_epochs_other_than_60_s_are_refused(tmp_path):
    with pytest.raises(ValueError):
        C.load(_write(tmp_path, "e.yaml", {"name": "e", "time": {"epoch_s": 120}}))


def test_epoch_sweep_cannot_bypass_the_check():
    """a sweep over time.epoch_s is checked on the expanded jobs."""
    cfg = C.load(data={"sweep": {"time.epoch_s": [120]}})
    with pytest.raises(ValueError):
        C.expand(cfg)
    assert len(C.expand(C.load(data={"sweep": {"time.epoch_s": [60]}}))) > 0


def test_publication_regime_through_the_resolved_config(tmp_path):
    """The YAML defaults are the paper's regime (report mode, 5 min usage-report delay), unlike bare simulate4()
    (oracle mode, no delay); a run through the resolved config records solver statistics and the fill switches."""
    p = _write(tmp_path, "p.yaml", {"name": "p", "seeds": [1], "time": {"warmup_h": 0.5, "measure_h": 1.0},
                                    "rush": {"window_h": [0.8, 1.0]}, "lifecycle": {"fill_pick": "heavy"},
                                    "sweep": {"policy": ["twotier@1e-2"], "controller": ["mpc-even"], "target": [48]}})
    cfg, jobs, _ = runner.prepare(p, out=str(tmp_path / "p.json"))
    assert cfg["information"]["mode"] == "report" and cfg["information"]["usage_report_delay_s"] == 300
    assert runner.make_life(jobs[0]).fill_pick == "heavy"
    row = runner.run_job(jobs[0])
    assert "error" not in row, row.get("tb")
    assert row["solver"].get("twotier_solves", 0) > 0 and row["solver"].get("mpce_solves", 0) > 0
