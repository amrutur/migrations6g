"""Generate the paper2 v6 experiment configs (YAML) and the cluster list files, one list per tier.

v6: the v5 tiers on the corrected observation boundary (reported/unreported sessions, every usage-derived
aggregate delayed by d_u), MPC-J executed site-then-least-loaded, unbiased fill sampling; plus tier 5, the extras
run on the workstation for v5 (oracle, standards-compatible, hysteresis) and the diagnostics.

    python docs/analysis/configs/paper2/v6/make_configs.py          # writes docs/analysis/configs/paper2/v6/<tier>/*.yaml and <tier>.list

Every config inherits base.yaml (seeds 1-10, dense targets, report-mode information, tuned MPC weights), so a change
there reaches every experiment. The YAML files are committed; rerun this script only to regenerate them.
"""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from convert_old_configs import convert  # noqa: E402  (the old world / rush keys -> traffic / topology)
OUT = "cluster/outputs/paper2/v6/{name}.json"
EXT = [40, 44, 46, 48, 50, 52, 56, 60]                  # extended targets (cost-range overlap for slower policies)

PLACE_CAP = ["jsq", "jsq-rate300", "jsq-ewma300", "p2c-ewma300", "jsq-risk-rate300", "jwq", "twotier", "twotier-fit"]
MIG_CAP = ["greedyr@1e-3", "greedyr@3e-3", "greedyr@1e-2", "twotier@1e-3", "twotier@3e-3", "greedyz@1e-2", "greedy-raw@1e-2", "greedyz-raw@1e-2", "greedyr-site@1e-2",
           "twotier@1e-2", "twotier-site@1e-2"]
PLACE_MIX = ["jsq-rate300", "jsq", "jsq-risk", "jsq-risk-rate300", "jsq-cap", "jsq-cap-rate300", "jsq-cap-risk-rate300",
             "p2c-ewma300", "jwq", "twotier", "twotier-fit"]
COUNT = ["reactive", "hpa", "mpc-even", "mpc-dist"]
CAPPED = {"world": {"site_slots": [8, 16, 16, 16]}, "measure": {"qos_threshold": 60.0}}
MIXED = {"world": {"cap_factor": [1, 2, 1, 1]}, "measure": {"qos_threshold": 60.0}}


def cfg(name, label, sweep, **extra):
    d = {"base": "../base.yaml", "name": f"{name}_v6s10", "label": label, "output": OUT.format(name=f"{name}_v6s10"),
         "sweep": sweep}
    for k, v in extra.items():
        d.setdefault(k, {}); d[k] = {**d[k], **v} if isinstance(v, dict) else v
    return d


def tiers():
    T = {}
    # ---- tier 1: count control, lifecycle procedure, required capability ----
    T["tier1"] = [
        cfg("count", "count control", {"policy": ["jsq"], "controller": COUNT}),
        cfg("count_db", "REACT with a 10 % dead band", {"policy": ["jsq"], "controller": ["hpa"]},
            controllers={"hpa": {"window_epochs": 1}}),
        cfg("count_cal", "count control, calendar oracle", {"policy": ["jsq"], "controller": ["mpc-even", "mpc-dist"]},
            controllers={"model": "cal"}),
        cfg("count_ramp", "count control, rush ramp", {"policy": ["jsq"], "controller": COUNT, "rush.ramp_min": [15, 30]}),
        cfg("count_spinup", "count control, spin-up", {"policy": ["jsq"], "controller": COUNT,
                                                       "spinup_s": [60, 300, 600, 900]}),
        cfg("lifecycle", "lifecycle procedure", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                                 "lifecycle.fill_rule": ["load", "count"]}),
        cfg("lifecycle_nofill", "no fill-assist", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"]},
            lifecycle={"fill_assist": False}),
        cfg("lifecycle_release", "release after 1 h", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"]},
            lifecycle={"drain_min": 60.0, "evac_release": True}),
        cfg("standards", "standards-only", {"policy": ["jsq"], "controller": COUNT + ["reactive-slow@180",
                                                                                    "reactive-slow@360"]},
            lifecycle={"preset": "standards"}),
        cfg("standards_ratchet", "standards-only, RATCHET", {"policy": ["jsq"], "controller": ["ratchet"],
                                                             "target": [32, 36, 40, 44, 48, 52]},
            lifecycle={"preset": "standards"}),
        cfg("req_mu", "migration rate", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                         "lifecycle.mu": [10, 30, 100, 300]}),
        cfg("req_scope", "evacuation scope", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                              "lifecycle.evac_scope": ["site_only", "any"]}),
        cfg("req_drain", "drain before evacuation", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                                     "lifecycle.drain_min": [15, 60]}),
        cfg("req_cooldown", "scale-down cooldown instead of drain", {"policy": ["jsq"],
                                                                      "controller": ["reactive-slow@15",
                                                                                     "reactive-slow@60"]}),
        cfg("req_limits", "global and receiver rate limits", {"policy": ["jsq"], "controller": ["reactive"],
                                                              "lifecycle.mu_global": [500, 2000],
                                                              "lifecycle.mu_recv": [100, 1000]}),
    ]
    # ---- tier 2: binding constraints ----
    T["tier2"] = [
        cfg("capped_place", "capped edge site", {"policy": PLACE_CAP, "controller": ["mpc-dist", "reactive"]}, **CAPPED),
        cfg("capped_mig_rb", "capped edge site, migration (REACT)", {"policy": MIG_CAP, "controller": ["reactive"]},
            **CAPPED),
        cfg("capped_mig_md", "capped edge site, migration (MPC-D)", {"policy": MIG_CAP, "controller": ["mpc-dist"]},
            **CAPPED),
        cfg("capped_tol", "capped edge site, greedy tolerance", {"policy": ["greedyz@1e-2", "greedyr@1e-2"],
                                                                 "controller": ["mpc-dist"],
                                                                 "planners.greedy.tol": [0.5, 1.0]}, **CAPPED),
        cfg("capped_xbudget_tt", "capped edge site, cross-site budget (TWO-TIER+M)",
            {"policy": ["twotier@1e-2"], "controller": ["mpc-dist"], "planners.twotier.cross_budget": [0.001, 0.003]},
            **CAPPED),
        cfg("capped_xbudget_gm", "capped edge site, cross-site budget (greedy)",
            {"policy": ["greedyz@1e-2"], "controller": ["mpc-dist"], "planners.greedy.cross_budget": [0.001, 0.003]},
            **CAPPED),
        cfg("mixed_md", "mixed-capacity fleet (MPC-D)", {"policy": PLACE_MIX, "controller": ["mpc-dist"],
                                                         "target": EXT}, **MIXED),
        cfg("mixed_rb", "mixed-capacity fleet (REACT)", {"policy": PLACE_MIX, "controller": ["reactive"],
                                                         "target": EXT}, **MIXED),
    ]
    # ---- tier 3: information, lifetimes, joint planning ----
    T["tier3"] = [
        *[cfg(f"stale_md_k{K}", f"stale and distributed views, {K} SMFs (MPC-D)",
              {"policy": ["jsq", "jsq-ewma300", "jsq-rate300", "p2c", "p2c-ewma300", "twotier", "static", "jwq", "jwq-wr"],
               "controller": ["mpc-dist"], "information.report_period_s": [10, 60, 300]}, information={"smf": K})
          for K in (4, 8)],
        cfg("stale_rb", "stale and distributed views (REACT)", {"policy": ["jsq", "jsq-ewma300", "jsq-rate300", "p2c",
                                                                           "p2c-ewma300", "twotier", "static", "jwq", "jwq-wr"],
                                                                "controller": ["reactive"], "information.smf": [4, 8],
                                                                "information.report_period_s": [60, 300]}),
        cfg("lifetimes", "session lifetimes", {"policy": ["jsq", "jsq-ewma300", "jsq-rate300", "greedy-raw@5e-4",
                                                          "greedyz-raw@5e-4", "twotier", "twotier@5e-4"],
                                               "controller": ["mpc-dist"],
                                               "world.dwell": [[1.0, 1800.0, 86400.0], [0.98, 1800.0, 86400.0],
                                                               [0.2, 1800.0, 86400.0]]}),
        cfg("routine_scope", "routine migration scope", {"policy": ["greedy@5e-4", "greedy-site@5e-4", "twotier@5e-4",
                                                                    "twotier-site@5e-4"], "controller": ["mpc-dist"]}),
        cfg("joint", "LP as count planner", {"policy": ["jsq-ewma300"], "controller": ["joint-mpc", "mpc-even"]}),
        cfg("joint_capped", "LP as count planner, capped edge site", {"policy": ["jsq-ewma300"],
                                                                       "controller": ["joint-mpc", "mpc-even"]}, **CAPPED),
    ]
    # ---- tier 4: sensitivities (information, CPU spread, load index, workload) ----
    T["tier4"] = [
        cfg("sens_delay", "usage-report delay", {"policy": ["jsq", "twotier@1e-2"], "controller": ["reactive", "mpc-dist"],
                                                 "information.usage_report_delay_s": [0, 900]}),
        cfg("sens_delay_capped", "usage-report delay, capped edge site",
            {"policy": ["twotier@1e-2", "greedyz@1e-2"], "controller": ["mpc-dist"],
             "information.usage_report_delay_s": [0, 900]}, **CAPPED),
        cfg("sens_cpu", "CPU-per-byte spread", {"policy": ["jsq", "jsq-rate300", "twotier"],
                                                "controller": ["reactive", "hpa", "mpc-dist"],
                                                "world.cpu_spread": [4.0, 23.0]}),
        cfg("sens_cpu_fill", "CPU-per-byte spread, fill ablation", {"policy": ["jsq"], "controller": ["reactive"],
                                                                    "world.cpu_spread": [4.0, 23.0],
                                                                    "lifecycle.fill_rule": ["load", "count"]}),
        cfg("sens_upfoi_02", "UpfOI weights 0.2/0.8", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"]},
            upfoi={"w_s": 0.2, "w_t": 0.8}),
        cfg("sens_upfoi_00", "UpfOI weights 0/1", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"]},
            upfoi={"w_s": 0.0, "w_t": 1.0}),
        cfg("sens_beta", "session-count share of the daily swing", {"policy": ["jsq"],
                                                                    "controller": ["reactive", "mpc-dist"],
                                                                    "world.beta": [0.3, 0.5],
                                                                    "lifecycle.fill_assist": [True, False]}),
        cfg("sens_long", "long-lifetime mean 6 h", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                                    "lifecycle.fill_assist": [True, False]},
            world={"dwell": [0.2, 1800.0, 21600.0]}),
        cfg("sens_heavy", "heaviness persistence", {"policy": ["jsq", "twotier"], "controller": ["reactive", "mpc-dist"],
                                                    "world.heaviness_redraw_h": [1.0, 6.0]}),
        cfg("sens_short_lifecycle", "all-short control for the lifecycle", {"policy": ["jsq"],
                                                                             "controller": ["reactive", "mpc-dist"],
                                                                             "lifecycle.fill_assist": [True, False]},
            world={"dwell": [1.0, 1800.0, 86400.0]}),
    ]
    # ---- tier 5: the v5 workstation extras and the diagnostics ----
    ORACLE = {"information": {"mode": "oracle", "usage_report_delay_s": 0}}
    T["tier5"] = [
        cfg("count_oracle", "count control, oracle information", {"policy": ["jsq"], "controller": COUNT}, **ORACLE),
        cfg("lifecycle_oracle", "lifecycle, oracle information", {"policy": ["jsq"], "controller": ["reactive", "mpc-dist"],
                                                                  "lifecycle.fill_rule": ["load", "count"]}, **ORACLE),
        cfg("standards_fill", "standards-compatible (fill by re-establishment)",
            {"policy": ["jsq"], "controller": COUNT + ["reactive-slow@180", "reactive-slow@360"]},
            lifecycle={"preset": "standards_fill"}),
        cfg("standards_fill_ratchet", "standards-compatible, RATCHET", {"policy": ["jsq"], "controller": ["ratchet"],
                                                                        "target": [40, 44, 48, 52]},
            lifecycle={"preset": "standards_fill"}),
        cfg("hyst_cooldown", "REACT with a scale-in hold", {"policy": ["jsq"],
                                                             "controller": ["reactive-slow@5", "reactive-slow@30"]}),
        cfg("hyst_band", "REACT with a dead band (HPA rule, one-epoch window)",
            {"policy": ["jsq"], "controller": ["hpa"], "controllers.hpa.tolerance": [0.05, 0.2]},
            controllers={"hpa": {"window_epochs": 1}}),
        # donor rule x session choice, at fixed placement, with and without delayed classification
        cfg("fill_2x2", "fill ablation: donor rule x session choice", {"policy": ["jsq"], "controller": ["reactive"],
                                                                     "lifecycle.fill_rule": ["load", "count"],
                                                                     "lifecycle.fill_pick": ["random", "heavy"],
                                                                     "information.usage_report_delay_s": [0, 300]}),
        # short sessions, immediate vs delayed classification, same execution
        cfg("short_delay", "short sessions: classification delay", {"policy": ["jsq", "twotier"],
                                                                     "controller": ["mpc-dist"],
                                                                     "world.dwell": [[1.0, 1800.0, 86400.0],
                                                                                     [0.98, 1800.0, 86400.0]],
                                                                     "information.usage_report_delay_s": [0, 300]}),
    ]
    return T


def main():
    for tier, cfgs in tiers().items():
        d = HERE / tier
        d.mkdir(exist_ok=True)
        paths = []
        for c in cfgs:
            p = d / f"{c['name']}.yaml"
            c = convert({**c, "base": "../base.yaml"})
            with open(p, "w") as fh:
                fh.write(f"# {c['label']} (generated by make_configs.py)\n")
                yaml.safe_dump(c, fh, sort_keys=False, default_flow_style=None)
            paths.append(str(p.relative_to(HERE.parents[4])))
        (HERE / f"{tier}.list").write_text("# " + tier + ": one config per PBS array element\n" + "\n".join(paths) + "\n")
        print(tier, len(paths), "configs")


if __name__ == "__main__":
    main()
