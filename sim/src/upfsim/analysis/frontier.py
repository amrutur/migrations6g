"""Paired equal-cost analysis of the regime runs (docs/joint_formulation.md section 11.1).

For each comparison, per seed: interpolate each policy's metrics (p99, peak, critical-QoS violation, migrations per
session-day) linearly in instance-hours at x* = the reference's mean instance-hours at T = 48; skip a seed if x* is
outside either curve's range. Report mean +- s.e. of the paired differences vs the reference over seeds.

    python -m upfsim.analysis.frontier
"""
import json
import os
from pathlib import Path

import numpy as np

# Result directory: $UPFSIM_DATA, else the repository's docs/figures/data (sim/src/upfsim/analysis -> repo root)
D = os.environ.get("UPFSIM_DATA", str(Path(__file__).resolve().parents[4] / "docs" / "figures" / "data")) + "/"


def load(*names, tag=""):
    """tag: prefix for policy keys, to compare the same policy across files (e.g. lifecycles, ramps)."""
    rows = []
    for n in names:
        rows += [dict(r, policy_key=tag + r.get("policy_key", "jsq")) for r in json.load(open(D + n)) if "error" not in r]
    return rows


BREAKS = ("forced", "fill_rel")   # mig_per_sess_day keys that are forced re-establishments (a session break each)
XKEY = "inst_h"  # energy axis for equal-energy interpolation: "inst_h" (per instance) or "cap_h" (capacity-weighted)


def curve(rows, pol, ctrl, seed):
    rr = sorted([r for r in rows if r["policy_key"] == pol and r["ctrl_key"] == ctrl and r["seed"] == seed],
                key=lambda r: r[XKEY])
    if len(rr) < 2:
        return None
    x = np.array([r[XKEY] for r in rr])
    m = dict(p99=[r["p99"] for r in rr], peak=[r["peak"] for r in rr], qos=[100 * r["qos_viol"] for r in rr],
             mig=[sum(r["mig_per_sess_day"].values()) for r in rr],
             routine=[r["mig_per_sess_day"].get("routine", 0.0) for r in rr],
             migx=[sum((r.get("mig_x_per_sess_day") or {}).values()) for r in rr],
             forced=[r["mig_per_sess_day"].get("forced", 0.0) for r in rr],
             scale_in=[r["n_scale_in"] for r in rr],
             # plan section E: moves (no break) and breaks (forced re-establishment) kept apart
             moves=[sum(v for k, v in r["mig_per_sess_day"].items() if k not in BREAKS) for r in rr],
             breaks=[sum(r["mig_per_sess_day"].get(k, 0.0) for k in BREAKS) for r in rr],
             scale_out=[r.get("n_scale_out", 0) for r in rr], refused=[r.get("n_refused", 0) for r in rr],
             moves_total=[sum(v for k, v in (r.get("mig_total") or {}).items() if k not in BREAKS) for r in rr],
             breaks_total=[sum((r.get("mig_total") or {}).get(k, 0) for k in BREAKS) for r in rr])
    return x, {k: np.array(v, float) for k, v in m.items()}


def at(c, xs):
    x, m = c
    if not (x[0] - 1e-9 <= xs <= x[-1] + 1e-9):
        return None
    return {k: float(np.interp(xs, x, v)) for k, v in m.items()}


MARGIN = dict(p99=2.0, inst_pct=2.0)   # agreed "small practical effect" margins


def ref_x(rows, ref, seed, target=48.0, xkey=None):
    """The reference's own cost (instance-hours) at the reference target in this seed."""
    xk = xkey or XKEY
    r = [x[xk] for x in rows if (x["policy_key"], x["ctrl_key"]) == ref and x["seed"] == seed and x["target"] == target]
    return r[0] if r else None


def paired(rows, ref, entry, metric="p99", seeds=None, estimand="per_seed", target=48.0, margin=None):
    """Paired difference entry - ref in `metric` at equal cost, with a 95 % t-interval.

    estimand "per_seed" (the paper's, from v5): seed s is compared at the reference's own instance-hours at the
    reference target in that seed; "common": at the reference's seed-mean instance-hours (v4's tables). Seeds whose
    curves do not cover the cost are left out; the result reports n and the reference's mean on the retained seeds.
    Returns dict(d, se, lo, hi, n, ref, val, verdict) with verdict "equivalent" (CI inside +-margin), "worse",
    "better" (CI outside zero) or "inconclusive"."""
    from scipy import stats
    seeds = seeds if seeds is not None else sorted({r["seed"] for r in rows})
    xs_common = np.mean([v for v in (ref_x(rows, ref, s, target) for s in seeds) if v is not None]) \
        if estimand == "common" else None
    d, rv, ev = [], [], []
    for s in seeds:
        xs = xs_common if estimand == "common" else ref_x(rows, ref, s, target)
        cr, ce = curve(rows, *ref, s), curve(rows, *entry, s)
        if xs is None or cr is None or ce is None:
            continue
        a, b = at(cr, xs), at(ce, xs)
        if a is None or b is None:
            continue
        d.append(b[metric] - a[metric]); rv.append(a[metric]); ev.append(b[metric])
    n = len(d)
    if n == 0:
        return dict(d=np.nan, se=np.nan, lo=np.nan, hi=np.nan, n=0, ref=np.nan, val=np.nan, verdict="no overlap")
    m = float(np.mean(d)); se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    h = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else np.nan
    lo, hi = m - h, m + h
    mg = margin if margin is not None else MARGIN.get(metric, np.inf)
    if n > 1 and np.isfinite(mg) and -mg < lo and hi < mg:   # no margin (moves, scale-ins): no equivalence verdict
        verdict = "equivalent"
    elif n > 1 and lo > 0:
        verdict = "worse" if metric in ("p99", "peak", "qos", "mig", "migx") else "higher"
    elif n > 1 and hi < 0:
        verdict = "better" if metric in ("p99", "peak", "qos", "mig", "migx") else "lower"
    else:
        verdict = "inconclusive"
    return dict(d=m, se=se, lo=lo, hi=hi, n=n, ref=float(np.mean(rv)), val=float(np.mean(ev)), verdict=verdict)


def interpolation_check(rows, entry, target=48.0, seeds=None):
    """Leave-one-out check of linear interpolation: predict each seed's measured point at `target` from its
    neighbouring targets and report the mean absolute error in p99 (to set beside the seed-to-seed s.e.)."""
    seeds = seeds if seeds is not None else sorted({r["seed"] for r in rows})
    err = []
    for s in seeds:
        rr = sorted([r for r in rows if (r["policy_key"], r["ctrl_key"]) == entry and r["seed"] == s], key=lambda r: r["target"])
        T = [r["target"] for r in rr]
        if target not in T:
            continue
        i = T.index(target)
        if 0 < i < len(rr) - 1:
            a, m, b = rr[i - 1], rr[i], rr[i + 1]
            xa, xm, xb = a[XKEY], m[XKEY], b[XKEY]
            if min(xa, xb) <= xm <= max(xa, xb) and xa != xb:
                pred = np.interp(xm, sorted([xa, xb]), [a["p99"], b["p99"]] if xa < xb else [b["p99"], a["p99"]])
                err.append(abs(pred - m["p99"]))
    return dict(mae=float(np.mean(err)) if err else np.nan, n=len(err))


def compare(title, rows, entries, seeds=(1, 2, 3)):
    """entries: [(policy, ctrl), ...]; the first is the reference."""
    rp, rc = entries[0]
    x48 = [r["inst_h"] for r in rows if r["policy_key"] == rp and r["ctrl_key"] == rc and r["target"] == 48.0]
    if not x48:
        print(f"\n### {title}: no reference rows"); return
    xs = float(np.mean(x48))
    print(f"\n### {title}   [reference {rp}/{rc}; at {xs:.0f} instance-hours]")
    print(f"  {'policy/ctrl':28s} {'p99':>6s} {'dp99':>13s} {'peak':>6s} {'dpeak':>13s} {'qos%':>7s} {'mig/s-d':>8s}"
          f" {'routine':>8s} {'x-site':>7s} {'forced':>7s} {'scale-in':>8s}  n")
    for pol, ctl in entries:
        vals, d99, dpk = [], [], []
        for s in seeds:
            cr, co = curve(rows, rp, rc, s), curve(rows, pol, ctl, s)
            if cr is None or co is None:
                continue
            a, b = at(cr, xs), at(co, xs)
            if a is None or b is None:
                continue
            vals.append(b); d99.append(b["p99"] - a["p99"]); dpk.append(b["peak"] - a["peak"])
        if not vals:
            print(f"  {pol + '/' + ctl:28s} (out of range)"); continue
        mean = {k: np.mean([v[k] for v in vals]) for k in vals[0]}
        se = lambda d: np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"  {pol + '/' + ctl:28s} {mean['p99']:6.1f} {np.mean(d99):+6.2f}±{se(d99):4.2f} {mean['peak']:6.1f}"
              f" {np.mean(dpk):+6.2f}±{se(dpk):4.2f} {mean['qos']:7.3f} {mean['mig']:8.2f} {mean['routine']:8.3f}"
              f" {mean['migx']:7.3f} {mean['forced']:7.3f} {mean['scale_in']:8.1f}  {len(vals)}")


def main():
    REF = "jsq-ewma300"
    for K, tau in [(4, 10), (4, 60), (8, 60), (8, 300)]:
        rows = load(f"regime1_K{K}_tau{tau}.json") + (load("regime1_K8_tau300_indep.json") if (K, tau) == (8, 300) else [])
        ps = ["jsq", "p2c-ewma300", "twotier"] + (["static", "jwq"] if (K, tau) == (8, 300) else [])
        compare(f"case 1  K={K} tau={tau}s  mpc-dist", rows, [(REF, "mpc-dist")] + [(p, "mpc-dist") for p in ps])
    for K, tau in [(4, 60), (8, 300)]:
        compare(f"case 1  K={K} tau={tau}s  reactive", load(f"regime1_K{K}_tau{tau}_reactive.json"),
                [(REF, "reactive")] + [(p, "reactive") for p in ["jsq", "p2c-ewma300", "twotier", "static", "jwq"]])
    for lvl in ("short", "mixed", "default"):
        rows = load(f"regime2_dwell_{lvl}.json") + (load("regime2_dwell_short_check.json") if lvl == "short" else [])
        ps = sorted({r["policy_key"] for r in rows} - {REF})
        compare(f"case 2  dwell={lvl}", rows, [(REF, "mpc-dist")] + [(p, "mpc-dist") for p in ps])
    for f, t in [("regime3A_site0_8slots.json", "case 3A  site 0 capped at 8"), ("regime3B_capmix.json", "case 3B  site 1 at 2x")]:
        for c in ("mpc-dist", "reactive"):
            compare(f"{t}  {c}", load(f), [(REF, c)] + [(p, c) for p in ["p2c-ewma300", "jwq", "twotier", "twotier-fit"]])
    for f, t in [("regime4_base.json", "case 4  base"), ("regime4_site0_8slots.json", "case 4  site 0 capped at 8")]:
        compare(t, load(f), [(REF, "mpc-even"), (REF, "joint-mpc")])


def main_v2():
    """2026-11-09 batches: items 12 (scope, standards-only), 15 (rate view), 16 (risk-aware JSQ), 17 (ramp)."""
    R = "jsq-rate300"
    for K, tau, c, old in [(8, 300, "mpc-dist", "regime1_K8_tau300.json"),
                           (8, 300, "reactive", "regime1_K8_tau300_reactive.json"),
                           (4, 60, "reactive", "regime1_K4_tau60_reactive.json")]:
        rows = load(f"regime1v2_K{K}_tau{tau}" + ("_reactive" if c == "reactive" else "") + ".json") + load(old)
        ps = sorted({r["policy_key"] for r in rows if r["ctrl_key"] == c} - {R})
        compare(f"case 1 v2  K={K} tau={tau}s  {c}", rows, [(R, c)] + [(p, c) for p in ps])
    for lvl in ("short", "mixed", "default"):
        rows = load(f"regime2v2_dwell_{lvl}.json")
        ps = sorted({r["policy_key"] for r in rows} - {R})
        compare(f"case 2 v2  dwell={lvl}", rows, [(R, "mpc-dist")] + [(p, "mpc-dist") for p in ps])
        compare(f"case 2 v2  dwell={lvl}  [ref raw JSQ]", rows, [("jsq", "mpc-dist")] + [(p, "mpc-dist") for p in ps if p != "jsq"])
    rows = load("regime2s_dwell_default.json") + load("regime2v2_dwell_default.json")
    compare("case 2 scope  dwell=default", rows, [(R, "mpc-dist")] + [(p, "mpc-dist") for p in
            ["greedyr@5e-4", "greedy@5e-4", "greedy-site@5e-4", "twotier@5e-4", "twotier-site@5e-4"]])
    rows = load("regime3Am_site0_8slots.json") + load("regime3A_site0_8slots.json")
    compare("case 3A migration + scope  mpc-dist", rows, [("jsq-ewma300", "mpc-dist")] + [(p, "mpc-dist") for p in
            ["twotier", "greedyr@1e-3", "greedyr@1e-2", "greedyr-site@1e-2", "twotier@1e-2", "twotier-site@1e-2"]])
    rows = load("regime3Bv2_capmix.json") + load("regime3B_capmix.json")
    for c in ("mpc-dist", "reactive"):
        compare(f"case 3B v2  {c}", rows, [(R, c)] + [(p, c) for p in
                ["jsq", "jsq-ewma300", "jsq-risk", "jsq-risk-rate300", "p2c-ewma300", "twotier", "twotier-fit"]])
    rows = load("joint_frontier_fit.json", tag="def:") + load("joint_frontier_standards.json", tag="std:")
    ctl = ["reactive", "hpa", "mpc-even", "mpc-dist"]
    compare("lifecycle: default", rows, [("def:jsq", c) for c in ctl])
    compare("lifecycle: standards-only", rows, [("std:jsq", c) for c in ctl])
    compare("lifecycle: standards vs default (ref default reactive)", rows,
            [("def:jsq", "reactive")] + [("std:jsq", c) for c in ctl])
    for m in (15, 30):
        rows = load(f"joint_frontier_ramp{m}.json") + load(f"joint_frontier_ramp{m}_cal.json", tag="cal:")
        compare(f"rush ramp {m} min (fit; cal = calendar oracle)", rows,
                [("jsq", c) for c in ctl] + [("cal:jsq", "mpc-even"), ("cal:jsq", "mpc-dist")])


if __name__ == "__main__":
    import sys
    main_v2() if "v2" in sys.argv[1:] else main()
