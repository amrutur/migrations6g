"""Run experiments from resolved configs: one job = one simulate4 run; rows are written as JSON, one file per config.

Each row holds the KPIs, the job's sweep values, the legacy keys the analysis reads (policy_key, ctrl_key,
target, spinup, seed, ...), and provenance: config name and digest, upfsim version and git revision.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import __version__
from . import config as C
from .engine import Life, simulate4
from .placement import Placement, Planner
from .smf import SMFConfig
from .registry import make_controller, make_joint, make_model, make_policy
from .world import build4

SLOW_KEYS = ("mpc-dist", "joint-mpc", "twotier")          # scheduling heuristic: start the slowest jobs first


def git_revision() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "--",
                                "sim/src"], capture_output=True, text=True, timeout=5).stdout.strip()
        return (sha or "unknown") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def make_world(cfg):
    wd, tm, ru, uo = cfg["world"], cfg["time"], cfg["rush"], cfg["upfoi"]
    noise = dict(wd["noise"]) if wd["noise"] else None
    rho = noise.pop("rho_loc", 0.9) if noise else 0.9
    return build4(util=wd["util"], upf_per_site=wd["slots_per_site"], cap_basis=wd["cap_basis"], beta=wd["beta"],
                  peak_trough=wd["peak_trough"], dwell=tuple(wd["dwell"]), sigma_h=wd["sigma_h"], noise=noise,
                  rho_loc=rho, site_types=tuple(wd["site_types"]), surge=tuple(ru["site_factor"]),
                  classes=wd["classes"], site_weights=wd["site_weights"], heaviness_probs=wd["heaviness_probs"],
                  upfoi_w=(uo["w_s"], uo["w_t"]), heaviness_redraw_h=wd["heaviness_redraw_h"],
                  cpu_spread=float(wd["cpu_spread"]),
                  surge_h=tuple(ru["window_h"]), surge_ramp_s=60.0 * ru["ramp_min"],
                  duration_h=tm["warmup_h"] + tm["measure_h"], warmup_h=tm["warmup_h"], dt=tm["dt_s"],
                  sess_per_upf=wd["sess_per_upf"], site_slots=wd["site_slots"], cap_factor=wd["cap_factor"])


def make_life(cfg):
    """Lifecycle parameters from the resolved config (presets are already applied by config.load)."""
    lc = cfg["lifecycle"]
    return dataclasses.replace(Life(), mu=float(lc["mu"]), T_d=60.0 * float(lc["drain_min"]),
                               fill_assist=bool(lc["fill_assist"]), evac_release=bool(lc["evac_release"]),
                               fill_release=bool(lc.get("fill_release", False)),
                               evac_scope=lc["evac_scope"], fill_tol=float(lc["fill_tol"]), fill_rule=lc["fill_rule"], fill_pick=lc.get("fill_pick", "random"),
                               target=float(lc["headroom_target"]), release_s=float(lc["release_s"]),
                               mu_global=None if lc["mu_global"] is None else float(lc["mu_global"]),
                               mu_recv=None if lc["mu_recv"] is None else float(lc["mu_recv"]))


def legacy_keys(cfg):
    """Row keys the v4 analysis code reads (studies/regime_compare_v3.py, upfsim.analysis)."""
    job, wd, tm, ru, lc, inf = cfg["job"], cfg["world"], cfg["time"], cfg["rush"], cfg["lifecycle"], cfg["information"]
    return dict(policy_key=job["policy"], ctrl_key=job["controller"], target=float(job["target"]),
                spinup=float(job["spinup_s"]), seed=job["seed"], model=cfg["controllers"]["model"],
                warmup_h=tm["warmup_h"], duration_h=tm["warmup_h"] + tm["measure_h"], rush_h=ru["window_h"],
                rush_ramp_min=ru["ramp_min"], smf=inf["smf"], tau=inf["report_period_s"], site_slots=wd["site_slots"],
                cap_factor=wd["cap_factor"], dwell=wd["dwell"], qos_thr=cfg["measure"]["qos_threshold"],
                life=lc["preset"], obs_mode=inf["mode"], d_u=inf["usage_report_delay_s"], obs_err=inf["obs_err"])


def run_job(cfg, trace=None, trace_detail=None) -> dict:
    """One simulation. Never raises: a failure becomes a row with `error` and `tb`, so a sweep survives it.
    trace: optional list, filled with the measured steps' (t, worst-UPF UpfOI, serving UPFs per site)."""
    t0 = time.time()
    meta = dict(config=cfg["name"], config_digest=cfg.get("_digest"), upfsim=__version__, git=cfg.get("_git"),
                job=cfg["job"])
    try:
        job, inf = cfg["job"], cfg["information"]
        slots = cfg["world"]["slots_per_site"]
        w = make_world(cfg)
        ctrl_cfg, plan_cfg = cfg["controllers"], cfg["planners"]
        md = make_model(ctrl_cfg, w)
        T, sp = float(job["target"]), float(job["spinup_s"])
        if job["controller"] == "joint-mpc":                       # MPC-J counts and advises site shares; the
            ctl = make_joint(T, sp, md, slots, ctrl_cfg)           # SMF executes them on the smoothed view
            pol = Placement(SMFConfig(view="ewma", view_tau_s=float(plan_cfg["view_tau_s"])), Planner(), "joint-mpc")
        else:
            pol = make_policy(job["policy"], plan_cfg)
            ctl = make_controller(job["controller"], T, sp, md, slots, ctrl_cfg)
        life = make_life(cfg)
        o = simulate4(w, pol, ctl, life=life, seed=job["seed"], spinup=sp, epoch=cfg["time"]["epoch_s"],
                      K=inf["smf"], tau=inf["report_period_s"], qos_thr=cfg["measure"]["qos_threshold"],
                      obs_mode=inf["mode"], d_u=inf["usage_report_delay_s"], obs_err=inf["obs_err"], trace=trace,
                      trace_detail=trace_detail)
        k = o.kpis(); k["imb"] = o.imb
        k.update(legacy_keys(cfg))
        k["evac_scope"] = life.evac_scope; k["mu"] = life.mu; k["drain_min"] = life.T_d / 60.0
        k["no_fill"] = not life.fill_assist; k["evac_release"] = life.evac_release
        k.update(meta)
        return k
    except Exception as e:
        row = dict(error=repr(e), tb=traceback.format_exc(), wall=time.time() - t0, **meta)
        try:
            row.update(legacy_keys(cfg))
        except Exception:
            pass
        return row


def prepare(path=None, overrides=None, data=None, out=None, seeds=None):
    """Resolve a config and return (cfg, jobs, output path)."""
    ov = dict(overrides or {})
    if seeds:
        ov["seeds"] = list(seeds)
    cfg = C.load(path, ov, data)
    cfg["_digest"] = C.digest(cfg); cfg["_git"] = git_revision()
    jobs = C.expand(cfg)
    for j in jobs:
        j["_digest"], j["_git"] = cfg["_digest"], cfg["_git"]
    dest = out or cfg["output"] or "sim/runs/{name}.json"
    return cfg, jobs, dest.format(name=cfg["name"])


def _slow(job):
    s = str(job["job"].get("controller")) + str(job["job"].get("policy"))
    return -sum(k in s for k in SLOW_KEYS)


def run_batch(prepared, workers=8, log=print):
    """Run several prepared configs in one worker pool, slowest jobs first; each config's JSON is written as soon
    as its jobs finish. `prepared` = [(cfg, jobs, out), ...]. Returns {out: rows}."""
    work = [(ci, k, jb) for ci, (_, jobs, _) in enumerate(prepared) for k, jb in enumerate(jobs)]
    work.sort(key=lambda x: _slow(x[2]))
    rows = {ci: [None] * len(p[1]) for ci, p in enumerate(prepared)}
    left = {ci: len(p[1]) for ci, p in enumerate(prepared)}
    log(f"{len(prepared)} configurations, {len(work)} jobs, {workers} workers")
    done, res = 0, {}
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(run_job, jb): (ci, k) for ci, k, jb in work}
        for f in as_completed(fut):
            ci, k = fut[f]; r = f.result(); rows[ci][k] = r; left[ci] -= 1; done += 1
            j = r.get("job", {})
            log(f"[{done}/{len(work)}] {os.path.basename(prepared[ci][2])} {j.get('policy')}/{j.get('controller')} "
                f"T{j.get('target')} s{j.get('seed')} wall {r.get('wall', 0):.0f}s" + (" ERROR" if "error" in r else ""))
            if left[ci] == 0:
                out = prepared[ci][2]
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                json.dump(rows[ci], open(out, "w"), indent=1, default=_json_default)
                log(f"=== wrote {out}")
                log(summary(rows[ci]))
                res[out] = rows[ci]
    return res


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def summary(rows) -> str:
    """Mean over seeds per (policy, controller, target, spin-up)."""
    out, groups = [], {}
    for r in rows:
        if "error" in r:
            continue
        groups.setdefault((r["policy_key"], r["ctrl_key"], r["target"], r["spinup"]), []).append(r)
    for (p, c, T, sp), rs in sorted(groups.items(), key=lambda x: tuple(map(str, x[0]))):
        m = lambda k: np.mean([r[k] for r in rs])
        mig = np.mean([sum(r["mig_per_sess_day"].values()) for r in rs])
        migx = np.mean([sum((r.get("mig_x_per_sess_day") or {}).values()) for r in rs])
        out.append(f"{p:18s} {c:14s} T {T:4.0f} sp {sp:4.0f}  inst-h {m('inst_h'):7.1f}  p99 {m('p99'):5.1f}  "
                   f"peak {m('peak'):5.1f}  qos {100 * m('qos_viol'):6.3f}%  moves/sess-day {mig:5.2f} "
                   f"(x-site {migx:4.2f})  n {len(rs)}")
    errs = sum("error" in r for r in rows)
    fails = {}
    for r in rows:
        for k, v in (r.get("solver") or {}).items():
            if not k.endswith("_solves"):
                fails[k] = fails.get(k, 0) + v
    out += [f"solver fallbacks/failures: {fails}"] if any(fails.values()) else []
    return "\n".join(out + ([f"ERRORS: {errs} of {len(rows)} jobs"] if errs else []))
