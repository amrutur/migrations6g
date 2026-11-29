"""Paper 2, v6 sweep: every table of the paper from the cluster results, with the per-seed paired estimand.

    python docs/analysis/paper2/v6.py                 # Markdown report to stdout
    python docs/analysis/paper2/v6.py > paper/results_report.md

Data: cluster/outputs/paper2/v6/*.json (48 configs, seeds 1-10; report-mode information, oracle cells in tier 5).
v6.1 (blind routine moves dealt to receivers independently of hidden type): the configs with routine migration are read from cluster/outputs/paper2/v6_1/*_v61s10.json when present,
and the confirmation rows from v6_1/confirm_*_v61s10.json (cluster), else docs/figures/data/v6_confirm_*.json.
v6.2 (slot-aware placement at the capped edge site, the paper's Sec. VII-D): cluster/outputs/paper2/v6_2 (section 12).

Three matchings, as in the paper (Sec. VI):
  * equal instance-hours (`frontier.paired`): seed s is compared at the reference's own instance-hours at target 48;
    95 % paired-t interval; "equivalent" = interval inside +-2 p99 points;
  * same target (lifecycle and capability variants, which move instance-hours as well as overload);
  * equal p99 (common cost, mixed fleet): each policy's instance-hours, moves and scale-outs interpolated, along its
    target sweep (adjacent targets only), at the reference's measured p99 at target 48 in that seed.

Every '±' is a 95 % t half-width over seeds (paired where a difference is shown).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from upfsim.analysis import frontier as F

ROOT = Path(__file__).resolve().parents[3]
CL = ROOT / "cluster" / "outputs" / "paper2" / "v6"
CL61 = ROOT / "cluster" / "outputs" / "paper2" / "v6_1"
V61 = {"capped_mig_rb", "capped_mig_md", "capped_tol", "capped_xbudget_tt", "capped_xbudget_gm", "lifetimes",
       "routine_scope", "sens_delay", "sens_delay_capped"}        # v6 configs with routine migration (rerun in v6.1)
WS = ROOT / "docs" / "figures" / "data"
SEEDS = tuple(range(1, 11))
T = 48.0
NAMES = {"reactive": "REACT", "hpa": "HPA", "mpc-even": "MPC-E", "mpc-dist": "MPC-D", "ratchet": "RATCHET",
         "joint-mpc": "MPC-J", "reactive-slow@15": "SLOW-15m", "reactive-slow@60": "SLOW-1h",
         "reactive-slow@180": "SLOW-3h", "reactive-slow@360": "SLOW-6h"}


def _path(name, rev=None):
    """File of a result set: the v6.1 rerun for the routine-migration configs when present (rev=None), else v6;
    rev="v6" forces the v6 file. Other names: the cluster directory, then the workstation data directory."""
    base = name.removesuffix("_v6s10")
    if rev != "v6" and base in V61 and (CL61 / f"{base}_v61s10.json").exists():
        return CL61 / f"{base}_v61s10.json"
    return CL / f"{name}.json" if (CL / f"{name}.json").exists() else WS / f"{name}.json"


def rev_of(name):
    return "v6.1" if _path(name).parent == CL61 else "v6"


def load(name, tag="", axes=(), ctrl_tag="", rev=None):
    """Rows of one result file; policy_key gets `tag` and the values of the sweep `axes` (job keys) appended, so the
    same policy under different settings stays apart; ctrl_key gets `ctrl_tag`."""
    p = _path(name, rev)
    out = []
    for r in json.load(open(p)):
        if "error" in r:
            continue
        suf = "".join(f"|{a.split('.')[-1]}={_v(r['job'].get(a))}" for a in axes)
        out.append(dict(r, policy_key=tag + r.get("policy_key", "jsq") + suf, ctrl_key=ctrl_tag + r["ctrl_key"]))
    return out


def _opt(name, **kw):
    """Rows of a result file that may not exist yet (workstation runs in progress)."""
    try:
        return load(name, **kw)
    except FileNotFoundError:
        return []


def confirm_rows(k):
    """Direct-run rows of confirmation cell k: the v6.1 cluster run if present, else the v6 workstation run."""
    p = CL61 / f"confirm_{k}_v61s10.json"
    if p.exists():
        return [dict(r, policy_key=r.get("policy_key", "jsq")) for r in json.load(open(p)) if "error" not in r]
    return _opt(f"v6_confirm_{k}")


def on_cluster():
    return (CL61 / "confirm_capped_gm1_v61s10.json").exists()


def _v(x):
    return x if not isinstance(x, list) else "/".join(f"{y:g}" for y in x)


def name(e):
    pol, ctl = e
    c = ctl.split(":")[-1]
    return f"{pol.replace('|', ' ')} / {ctl.replace(c, NAMES.get(c, c))}"     # '|' would split a Markdown cell


# ---------------------------------------------------------------------------------------------------- formatting
def ci(p, digits=2):
    if p["n"] == 0:
        return "no overlap"
    h = (p["hi"] - p["lo"]) / 2 if np.isfinite(p["hi"]) else np.nan
    star = "*" if np.isfinite(p["lo"]) and (p["lo"] > 0 or p["hi"] < 0) else ""      # *: interval excludes zero
    return f"{p['d']:+.{digits}f} ± {h:.{digits}f}{star} (n={p['n']}{', ' + p['verdict'].replace('inconclusive', 'unresolved')})"


def mse(v, digits=1):
    """mean ± 95 % t half-width over seeds (the name is historical)."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return "—"
    return f"{v.mean():.{digits}f} ± {half(v):.{digits}f}"


def at_target(rows, e, target=T):
    return [r for r in rows if (r["policy_key"], r["ctrl_key"]) == e and r["target"] == target]


def _moves(r):
    return sum(v for k, v in r["mig_per_sess_day"].items() if k not in F.BREAKS)


def _breaks(r):
    return sum(r["mig_per_sess_day"].get(k, 0.0) for k in F.BREAKS)


# ---------------------------------------------------------------------------------------------------- tables
def table_equal_h(title, rows, ref, entries, note=""):
    """Equal instance-hours: dp99, dpeak, dmoves, dbreaks, dscale-outs, refused vs the reference."""
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    rr = at_target(rows, ref)
    if not rr:
        print("(no reference rows)\n"); return
    print(f"Reference {name(ref)} at target {T:g}: {mse([r['inst_h'] for r in rr], 0)} h, p99 "
          f"{mse([r['p99'] for r in rr])}, peak {mse([r['peak'] for r in rr])}, exposure "
          f"{mse([100 * r['qos_viol'] for r in rr], 3)} %, moves/sess-day "
          f"{mse([_moves(r) for r in rr], 2)}, breaks/sess-day {mse([_breaks(r) for r in rr], 2)}, scale-outs "
          f"{mse([r['n_scale_out'] for r in rr], 0)}, refused {mse([r.get('n_refused', 0) for r in rr], 0)}; "
          f"interpolation MAE {F.interpolation_check(rows, ref)['mae']:.2f} p99 points\n")
    print("| vs reference | Δp99 | Δpeak | Δexposure (% time) | Δmoves/sess-day | Δx-site/sess-day | Δbreaks/sess-day | "
          "Δscale-outs | refused | own T48 h, p99 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for e in entries:
        p = {m: F.paired(rows, ref, e, m, seeds=SEEDS) for m in ("p99", "peak", "qos", "moves", "migx", "breaks",
                                                                  "scale_out", "refused")}
        own = at_target(rows, e)
        o = f"{np.mean([r['inst_h'] for r in own]):.0f}, {np.mean([r['p99'] for r in own]):.1f}" if own else "—"
        print(f"| {name(e)} | {ci(p['p99'])} | {ci(p['peak'], 1)} | {ci(p['qos'], 3)} | {ci(p['moves'])} | {ci(p['migx'])} | "
              f"{ci(p['breaks'])} | "
              f"{ci(p['scale_out'], 0)} | {p['refused']['val']:.0f} | {o} |")


def table_target(title, groups, target=T, note=""):
    """Same target: mean +- s.e. over seeds. groups: [(label, rows, (pol, ctl)), ...]."""
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    print("| variant | target | inst-h | p99 | peak | QoS viol % | moves/sess-day (fill, evac, routine) | x-site | "
          "breaks/sess-day (fill, forced) | scale-outs | refused | n |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, rows, e, *tg in groups:
        t = tg[0] if tg else target
        rr = at_target(rows, e, t)
        if not rr:
            print(f"| {lab} | {t:g} | (no rows) |"); continue
        g = lambda k: np.mean([r["mig_per_sess_day"].get(k, 0.0) for r in rr])
        print(f"| {lab} | {t:g} | {mse([r['inst_h'] for r in rr], 0)} | {mse([r['p99'] for r in rr])} | "
              f"{mse([r['peak'] for r in rr])} | {mse([100 * r['qos_viol'] for r in rr], 2)} | "
              f"{np.mean([_moves(r) for r in rr]):.2f} ({g('fill'):.2f}, {g('evac'):.2f}, {g('routine'):.3f}) | "
              f"{np.mean([sum((r.get('mig_x_per_sess_day') or {}).values()) for r in rr]):.2f} | "
              f"{np.mean([_breaks(r) for r in rr]):.2f} ({g('fill_rel'):.2f}, {g('forced'):.2f}) | "
              f"{np.mean([r['n_scale_out'] for r in rr]):.0f} | {np.mean([r.get('n_refused', 0) for r in rr]):.0f} | "
              f"{len(rr)} |")


def half(v):
    """95 % t half-width of the mean of v (nan for n < 2). Every '±' in this report is this quantity."""
    from scipy import stats
    v = np.asarray(v, float)
    return float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan


P99_MODE = "adjacent"     # equal-p99 estimand: "adjacent" (deterministic target policy) | "envelope" (sorted by p99)


def _metrics(r):
    return dict(H=r["inst_h"], M=sum(v for k, v in r["mig_total"].items() if k not in F.BREAKS),
                B=sum(r["mig_total"].get(k, 0) for k in F.BREAKS), S=r["n_scale_out"], cap=r.get("cap_h", np.nan))


def at_p99(rows, e, seed, p_ref, mode=None):
    """Entry e at p99 = p_ref in this seed: instance-hours H, moves M, breaks B (totals), scale-outs S, capacity-hours.

    "adjacent": the estimand is a deterministic target policy, so only segments between ADJACENT
    targets are interpolated; if the curve crosses p_ref more than once, the lowest-cost crossing is taken and
    `cross` counts them. "envelope": points sorted by p99 and interpolated in that order (the earlier analysis;
    it can join non-adjacent targets). None if p_ref is outside the entry's range."""
    mode = mode or P99_MODE
    rr = sorted([r for r in rows if (r["policy_key"], r["ctrl_key"]) == e and r["seed"] == seed],
                key=lambda r: r["target"])
    if len(rr) < 2:
        return None
    p = np.array([r["p99"] for r in rr]); mm = [_metrics(r) for r in rr]
    if mode == "envelope":
        o = np.argsort(p)
        if not (p[o][0] - 1e-9 <= p_ref <= p[o][-1] + 1e-9):
            return None
        return {k: float(np.interp(p_ref, p[o], np.array([m[k] for m in mm], float)[o])) for k in mm[0]} | {"cross": 1}
    cands = []
    for i in range(len(rr) - 1):
        lo, hi = min(p[i], p[i + 1]), max(p[i], p[i + 1])
        if lo - 1e-9 <= p_ref <= hi + 1e-9:
            a = 0.0 if hi - lo < 1e-12 else (p_ref - p[i]) / (p[i + 1] - p[i])
            cands.append({k: float(mm[i][k] + a * (mm[i + 1][k] - mm[i][k])) for k in mm[0]})
    if not cands:
        return None
    best = min(cands, key=lambda c: c["H"])
    return best | {"cross": len(cands)}


PRICES = ((0.0, 0.0), (0.05, 0.0), (0.0, 0.5), (0.05, 0.5))     # (c_m inst-s per move, c_s inst-h per scale-out)


def _boot_ratio(num, den, scale=1.0, B=4000, seed=0):
    """Break-even -mean(num)/mean(den) with a 95 % bootstrap (over seeds) percentile interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if abs(den.mean()) < 1e-12:
        return "—"
    rng = np.random.default_rng(seed); n = len(num)
    idx = rng.integers(0, n, (B, n)); dm = den[idx].mean(1)
    r = -num[idx].mean(1) / np.where(np.abs(dm) < 1e-12, np.nan, dm) * scale
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return f"{-num.mean() / den.mean() * scale:.3g} [{lo:.3g}, {hi:.3g}]"


def common_cost(title, rows, ref, entries, note=""):
    """Common cost J = H + c_m M + c_s S at equal p99 (the reference's measured p99 at target 48, per seed). Per seed: dH, dM, dS (entry - reference), then
      * each component's mean with its 95 % paired half-width; dH % is the mean of the per-seed percentages;
      * dJ for the price pairs PRICES, with its paired interval (covariance between components kept);
      * break-even c_m* (c_s = 0) and c_s* (c_m = 0) from the means, with a bootstrap interval over seeds;
      * verdict: "dominates"/"dominated" only if ALL THREE component intervals exclude zero on the same side;
        "trade-off" if resolved components disagree; otherwise "unresolved"."""
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    print("| vs reference (equal p99) | ΔH inst-h | ΔH % | Δmoves (M) | Δscale-outs | "
          + " | ".join(f"ΔJ (c_m={cm:g}, c_s={cs:g})" for cm, cs in PRICES)
          + " | c_m* inst-s/move (c_s=0) | c_s* inst-h/scale-out (c_m=0) | verdict | n | multi-cross |")
    print("|---|---|---|---|---|" + "---|" * len(PRICES) + "---|---|---|---|---|")
    for e in entries:
        d = []
        for s in SEEDS:
            r0 = [r for r in at_target(rows, ref) if r["seed"] == s]
            if not r0:
                continue
            a, b = at_p99(rows, ref, s, r0[0]["p99"]), at_p99(rows, e, s, r0[0]["p99"])
            if a is None or b is None:
                continue
            d.append({k: b[k] - a[k] for k in ("H", "M", "B", "S")} | {"pct": 100 * (b["H"] / a["H"] - 1),
                                                                         "x": b["cross"] > 1})
        if not d:
            print(f"| {name(e)} | no overlap |"); continue
        v = {k: np.array([x[k] for x in d], float) for k in ("H", "M", "S", "pct")}
        res = {k: (0 if not (abs(v[k].mean()) > half(v[k])) else np.sign(v[k].mean())) for k in ("H", "M", "S")}
        sg = set(res.values())
        verdict = ("dominates" if sg == {-1.0} else "dominated" if sg == {1.0} else
                   "trade-off" if {-1.0, 1.0} <= sg else "unresolved")
        dj = []
        for cm, cs in PRICES:
            j = v["H"] + cm / 3600.0 * v["M"] + cs * v["S"]
            dj.append(f"{j.mean():+.1f} ± {half(j):.1f}")
        print(f"| {name(e)} | {v['H'].mean():+.1f} ± {half(v['H']):.1f} | {v['pct'].mean():+.2f} ± {half(v['pct']):.2f} | "
              f"{v['M'].mean() / 1e6:+.2f} ± {half(v['M']) / 1e6:.2f} | {v['S'].mean():+.0f} ± {half(v['S']):.0f} | "
              + " | ".join(dj) + f" | {_boot_ratio(v['H'], v['M'], 3600.0)} | {_boot_ratio(v['H'], v['S'])} | "
              f"{verdict} | {len(d)} | {sum(x['x'] for x in d)} |")


def equal_p99_hours(title, rows, ref, entries):
    """Mixed fleet at the reference's p99 (adjacent-target estimand). With inst_h (a 2x UPF counts 1) and cap_h (it
    counts 2): standard-UPF hours H_std = 2 inst_h - cap_h, big-UPF hours H_big = cap_h - inst_h, and the energy for a
    big UPF drawing r times a standard one is E(r) = (2 - r) inst_h + (r - 1) cap_h. Reports the saving in E(r)
    against the reference and the break-even r at which it vanishes (per seed, then mean ± 95 % half-width)."""
    RS = (1.0, 1.5, 1.75, 2.0)
    print(f"\n### {title}\n")
    print("| policy | H_std | H_big | " + " | ".join(f"saving r={r:g} (%)" for r in RS) + " | break-even r | n |")
    print("|---|---|---|" + "---|" * (len(RS) + 2))
    for e in [ref] + list(entries):
        sav = {r: [] for r in RS}; be = []; hs_, hb_ = [], []
        for s in SEEDS:
            r0 = [r for r in at_target(rows, ref) if r["seed"] == s]
            if not r0:
                continue
            a, b = at_p99(rows, ref, s, r0[0]["p99"]), at_p99(rows, e, s, r0[0]["p99"])
            if a is None or b is None:
                continue
            ir, cr, ip, cp = a["H"], a["cap"], b["H"], b["cap"]
            hs_.append(2 * ip - cp); hb_.append(cp - ip)
            for r in RS:
                sav[r].append(100 * (1 - ((2 - r) * ip + (r - 1) * cp) / ((2 - r) * ir + (r - 1) * cr)))
            di, dc = ip - ir, cp - cr
            if abs(dc - di) > 1e-9:
                be.append((dc - 2 * di) / (dc - di))
        n = len(hs_)
        if not n:
            print(f"| {name(e)} | no overlap |"); continue
        print(f"| {name(e)} | {np.mean(hs_):.0f} | {np.mean(hb_):.0f} | " + " | ".join(mse(sav[r]) for r in RS)
              + f" | {mse(be, 2) if e != ref and be else '—'} | {n} |")


def head_to_head(title, pairs, note=""):
    """Directly run cells (confirmation runs), paired by seed: a - b on every axis. pairs: [(label, rows_a, rows_b)]."""
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    ax = [("p99", lambda r: r["p99"], 2), ("peak", lambda r: r["peak"], 1),
          ("critical-session exposure above threshold (% of time)", lambda r: 100 * r["qos_viol"], 3),
          ("cross-site moves/sess-day", lambda r: sum((r.get("mig_x_per_sess_day") or {}).values()), 3),
          ("all moves/sess-day", _moves, 2), ("routine moves/sess-day", lambda r: r["mig_per_sess_day"].get("routine", 0.0), 2),
          ("scale-outs", lambda r: r["n_scale_out"], 0), ("instance-hours", lambda r: r["inst_h"], 0)]
    for lab, ra, rb in pairs:
        A = {r["seed"]: r for r in ra if "error" not in r}; Bm = {r["seed"]: r for r in rb if "error" not in r}
        ss = sorted(set(A) & set(Bm))
        print(f"**{lab}** (n = {len(ss)})\n")
        print("| quantity | first | second | paired difference ± 95 % | verdict |"); print("|---|---|---|---|---|")
        for nm, f, dg in ax:
            a = np.array([f(A[s]) for s in ss], float); b = np.array([f(Bm[s]) for s in ss], float); d = a - b
            h = half(d)
            vd = "unresolved" if abs(d.mean()) <= h else ("higher" if d.mean() > 0 else "lower")
            if nm == "p99" and abs(d.mean()) + h < F.MARGIN["p99"]:
                vd = "equivalent (within ±2)"
            print(f"| {nm} | {a.mean():.{dg}f} | {b.mean():.{dg}f} | {d.mean():+.{dg}f} ± {h:.{dg}f} | {vd} |")
        print()


# ---------------------------------------------------------------------------------------------------- report
COUNT = ["reactive", "hpa", "mpc-even", "mpc-dist"]
J = lambda c: ("jsq", c)


def count_section():
    print("\n## 1. Count control (JSQ, full-migration lifecycle)")
    base = load("count_v6s10") + load("count_db_v6s10", ctrl_tag="db:") + load("count_cal_v6s10", ctrl_tag="cal:") \
        + load("req_cooldown_v6s10") + load("count_oracle_v6s10", tag="oracle:")
    rivals = [J(c) for c in COUNT[1:]] + [J("db:hpa"), J("reactive-slow@15"), J("reactive-slow@60"),
                                          J("cal:mpc-even"), J("cal:mpc-dist")]
    table_equal_h("1a. Step rush, report-mode information (the paper's default)", base, J("reactive"), rivals,
                  "db:hpa = REACT with a 10 % dead band, one-epoch window; cal: = calendar-oracle forecast; "
                  "SLOW = scale-in cooldown.")
    common_cost("1b. Common cost at equal p99 (plan section E)", base, J("reactive"), rivals)
    hy = base + _opt("hyst_cooldown_v6s10") + _opt("hyst_band_v6s10", axes=("controllers.hpa.tolerance",), ctrl_tag="db:")
    hyst = [J("reactive-slow@5"), J("reactive-slow@15"), J("reactive-slow@30"), J("reactive-slow@60"),
            ("jsq|tolerance=0.05", "db:hpa"), J("db:hpa"), ("jsq|tolerance=0.2", "db:hpa")]
    hyst = [e for e in hyst if any((r["policy_key"], r["ctrl_key"]) == e for r in hy)]
    table_equal_h("1b'. Hysteresis-tuned greedy rival: cooldown 5-60 min, dead band 5-20 % (ref REACT)", hy,
                  J("reactive"), hyst)
    common_cost("1b''. Common cost of the hysteresis rivals (ref REACT)", hy, J("reactive"), hyst)
    best = J("reactive-slow@15")
    table_equal_h("1b'''. MPC-E against the cooldown rival SLOW-15m (ref SLOW-15m)", hy, best,
                  [J("mpc-even"), J("cal:mpc-even")] + [e for e in hyst if e != best])
    common_cost("1b''''. Common cost against SLOW-15m", hy, best,
                [J("mpc-even"), J("cal:mpc-even")] + [e for e in hyst if e != best])
    table_equal_h("1c. Oracle information (exact, instant heaviness)", base, ("oracle:jsq", "reactive"),
                  [("oracle:jsq", c) for c in COUNT[1:]])
    common_cost("1d. Common cost, oracle information", base, ("oracle:jsq", "reactive"),
                [("oracle:jsq", c) for c in COUNT[1:]])
    table_equal_h("1e. Report vs oracle information (same controller; reference REACT/oracle)", base,
                  ("oracle:jsq", "reactive"), [J(c) for c in COUNT])
    ramp = load("count_ramp_v6s10", axes=("rush.ramp_min",))
    for m in (15, 30):
        p = f"jsq|ramp_min={m}"
        table_equal_h(f"1f. Rush ramp {m} min", ramp, (p, "reactive"), [(p, c) for c in COUNT[1:]])
    sp = load("count_spinup_v6s10", axes=("spinup_s",))
    for s in (60, 300, 600, 900):
        p = f"jsq|spinup_s={s}"
        table_equal_h(f"1g. Spin-up {s} s", sp, (p, "reactive"), [(p, c) for c in COUNT[1:]])
        common_cost(f"1h. Common cost, spin-up {s} s", sp, (p, "reactive"), [(p, c) for c in COUNT[1:]])


def lifecycle_section():
    print("\n## 2. Lifecycle (same target)")
    lc = load("lifecycle_v6s10", axes=("lifecycle.fill_rule",))
    nf, rel = load("lifecycle_nofill_v6s10"), load("lifecycle_release_v6s10")
    std, rat = load("standards_v6s10"), load("standards_ratchet_v6s10")
    sf, sfr = load("standards_fill_v6s10"), load("standards_fill_ratchet_v6s10")
    lo = load("lifecycle_oracle_v6s10", tag="oracle:", axes=("lifecycle.fill_rule",))
    G = []
    for c in ("reactive", "mpc-dist"):
        G += [(f"default (fill by load), {NAMES[c]}", lc, ("jsq|fill_rule=load", c)),
              (f"fill by count, {NAMES[c]}", lc, ("jsq|fill_rule=count", c)),
              (f"no fill-assist, {NAMES[c]}", nf, J(c)),
              (f"re-establish after 1 h drain, {NAMES[c]}", rel, J(c)),
              (f"standards-only, {NAMES[c]}", std, J(c)),
              (f"standards + fill by re-establishment, {NAMES[c]}", sf, J(c))]
    G += [("standards-only, SLOW-3h", std, J("reactive-slow@180")), ("standards-only, SLOW-6h", std,
                                                                      J("reactive-slow@360"))]
    G += [(f"standards-only, RATCHET (T={t})", rat, J("ratchet"), t) for t in (36, 40, 44, 48, 52)]
    G += [(f"standards + fill by re-est., RATCHET (T={t})", sfr, J("ratchet"), t) for t in (40, 44, 48, 52)]
    G += [(f"oracle info, fill by {f}, {NAMES[c]}", lo, (f"oracle:jsq|fill_rule={f}", c))
          for c in ("reactive", "mpc-dist") for f in ("load", "count")]
    table_target("2a. Lifecycle variants at target 48 (RATCHET at the stated target)", G)
    for lab, rows in (("standards-only", std), ("standards + fill by re-establishment", sf),
                      ("re-establish after 1 h drain", rel)):
        ents = [J(c) for c in COUNT[1:] + ["reactive-slow@180", "reactive-slow@360"] if
                at_target(rows, J(c))]
        table_equal_h(f"2b. Count controllers under {lab} (equal instance-hours vs REACT)", rows, J("reactive"), ents)
    both = load("lifecycle_v6s10", tag="def:", axes=("lifecycle.fill_rule",)) + load("standards_fill_v6s10", tag="sf:") \
        + load("lifecycle_release_v6s10", tag="rel:")
    table_equal_h("2c. Fill by re-establishment vs full-migration lifecycle (equal instance-hours, ref default REACT)", both,
                  ("def:jsq|fill_rule=load", "reactive"), [("sf:jsq", "reactive"), ("rel:jsq", "reactive"),
                                                           ("sf:jsq", "mpc-dist"), ("def:jsq|fill_rule=load", "mpc-dist")])


def spread_section():
    """Seed spread of p99 with and without fill-assist (REACT, JSQ): per-target s.d., seed/target/residual variance
    of the standards-only p99 matrix, and what the seed effect tracks at target 48."""
    from scipy import stats
    print("\n### 2d. Seed spread of p99: standards-only against the full-migration lifecycle (REACT)\n")
    sets = (("full-migration lifecycle", load("count_v6s10")), ("standards-only", load("standards_v6s10")))
    print("| lifecycle | " + " | ".join(f"s.d. T{t:g}" for t in (40, 44, 46, 48, 50, 52, 56)) + " | p99 range T48 | "
          "within-site gap T48 (max - mean) |")
    print("|---|" + "---|" * 9)
    for lab, rows in sets:
        sd = [np.std([r["p99"] for r in at_target(rows, J("reactive"), t)], ddof=1) for t in (40, 44, 46, 48, 50, 52, 56)]
        r48 = at_target(rows, J("reactive"))
        p = [r["p99"] for r in r48]; g = [r["imb"]["load"] for r in r48]
        print(f"| {lab} | " + " | ".join(f"{x:.1f}" for x in sd) + f" | {min(p):.0f}–{max(p):.0f} | "
              f"{min(g):.2f}–{max(g):.2f} |")
    rows = sets[1][1]
    ts = sorted({r["target"] for r in rows})
    M = np.array([[next(r["p99"] for r in at_target(rows, J("reactive"), t) if r["seed"] == s) for t in ts] for s in SEEDS])
    se, te = M.mean(1) - M.mean(), M.mean(0) - M.mean()
    res = M - M.mean() - se[:, None] - te[None, :]
    r48 = sorted(at_target(rows, J("reactive")), key=lambda r: r["seed"])
    p = [r["p99"] for r in r48]
    rho = {k: stats.spearmanr([f(r) for r in r48], p)[0] for k, f in
           (("within-site gap", lambda r: r["imb"]["load"]), ("scale-outs", lambda r: r["n_scale_out"]),
            ("instance-hours", lambda r: r["inst_h"]))}
    print(f"\nStandards-only p99 (seeds x targets): variance of the seed effect {np.var(se):.1f}, target effect "
          f"{np.var(te):.1f}, residual {np.var(res):.1f}. Spearman with p99 at T48: "
          + ", ".join(f"{k} {v:.2f}" for k, v in rho.items()) + ".")


def required_section():
    print("\n## 3. Required migration capability (same target)")
    lc = load("lifecycle_v6s10", axes=("lifecycle.fill_rule",))
    mu = load("req_mu_v6s10", axes=("lifecycle.mu",))
    dr = load("req_drain_v6s10", axes=("lifecycle.drain_min",))
    sc = load("req_scope_v6s10", axes=("lifecycle.evac_scope",))
    cd = load("req_cooldown_v6s10")
    lim = load("req_limits_v6s10", axes=("lifecycle.mu_global", "lifecycle.mu_recv"))
    G = []
    for c in ("reactive", "mpc-dist"):
        G += [(f"default mu=1000/s, {NAMES[c]}", lc, ("jsq|fill_rule=load", c))]
        G += [(f"mu={m}/s, {NAMES[c]}", mu, (f"jsq|mu={m}", c)) for m in (300, 100, 30, 10)]
        G += [(f"drain {m} min, {NAMES[c]}", dr, (f"jsq|drain_min={m}", c)) for m in (15, 60)]
        G += [(f"evac scope {s}, {NAMES[c]}", sc, (f"jsq|evac_scope={s}", c)) for s in ("site_only", "any")]
    G += [(f"{NAMES[c]} (cooldown, no drain)", cd, J(c)) for c in ("reactive-slow@15", "reactive-slow@60")]
    G += [(f"REACT, mu_global={g}/s, mu_recv={v}/s", lim, (f"jsq|mu_global={g}|mu_recv={v}", "reactive"))
          for g in (500, 2000) for v in (100, 1000)]
    table_target("3a. Capability variants at target 48", G)


def capped_section():
    print("\n## 4. Capped edge site (site 0: 8 slots)")
    pl = load("capped_place_v6s10")
    for c in ("mpc-dist", "reactive"):
        table_equal_h(f"4a. Placement, {NAMES[c]} (ref JSQ-S = jsq-ewma300, as in the paper)", pl,
                      ("jsq-ewma300", c), [(p, c) for p in sorted({r["policy_key"] for r in pl}) if p != "jsq-ewma300"])
        table_equal_h(f"4a'. Placement, {NAMES[c]} (ref JSQ)", pl, ("jsq", c),
                      [(p, c) for p in sorted({r["policy_key"] for r in pl}) if p != "jsq"])
    for f, c in (("capped_mig_md_v6s10", "mpc-dist"), ("capped_mig_rb_v6s10", "reactive")):
        rows = load(f) + load("capped_place_v6s10")
        ps = sorted({r["policy_key"] for r in load(f)})
        for ref in ("jsq-ewma300", "jsq", "jsq-rate300"):
            table_equal_h(f"4b. Migration, {NAMES[c]} (ref {ref})", rows, (ref, c), [(p, c) for p in ps])
    tol = load("capped_tol_v6s10", axes=("planners.greedy.tol",)) + load("capped_place_v6s10")
    table_equal_h("4c. Greedy tolerance (MPC-D, ref JSQ-S)", tol, ("jsq-ewma300", "mpc-dist"),
                  [(p, "mpc-dist") for p in sorted({r["policy_key"] for r in tol}) if "|tol" in p])
    xb = load("capped_xbudget_tt_v6s10", axes=("planners.twotier.cross_budget",)) \
        + load("capped_xbudget_gm_v6s10", axes=("planners.greedy.cross_budget",)) + load("capped_place_v6s10") \
        + load("capped_mig_md_v6s10")
    table_equal_h("4d. Cross-site budget (MPC-D, ref JSQ-S)", xb, ("jsq-ewma300", "mpc-dist"),
                  [(p, "mpc-dist") for p in sorted({r["policy_key"] for r in xb}) if "|cross_budget" in p]
                  + [("twotier@1e-2", "mpc-dist"), ("greedyz@1e-2", "mpc-dist")])
    hh = load("capped_mig_md_v6s10")
    table_equal_h("4d'. LP vs greedy migration head-to-head (MPC-D, ref the best greedy, JSQ-R+GM at 0.1 %)", hh,
                  ("greedyr@1e-3", "mpc-dist"), [("twotier@1e-2", "mpc-dist"), ("twotier-site@1e-2", "mpc-dist")])
    hr = load("capped_mig_rb_v6s10")
    table_equal_h("4d''. LP vs greedy migration head-to-head (REACT, ref JSQ-R+GM at 0.1 %)", hr,
                  ("greedyr@1e-3", "reactive"), [("twotier@1e-2", "reactive"), ("twotier-site@1e-2", "reactive")])
    table_equal_h("4f. Exposure against movement at the capped site (MPC-D; ref JSQ-R, the strongest non-migrating "
                  "greedy rule): both planners over their movement budgets", xb, ("jsq-rate300", "mpc-dist"),
                  [("greedyr@1e-3", "mpc-dist"), ("greedyr@1e-2", "mpc-dist"), ("greedyz@1e-2|cross_budget=0.001", "mpc-dist"),
                   ("greedyz@1e-2|cross_budget=0.003", "mpc-dist"), ("greedyz@1e-2", "mpc-dist"),
                   ("twotier@1e-2|cross_budget=0.001", "mpc-dist"), ("twotier@1e-2|cross_budget=0.003", "mpc-dist"),
                   ("twotier@1e-2", "mpc-dist"), ("twotier-fit", "mpc-dist"), ("jsq-ewma300", "mpc-dist")],
                  "greedyr@rho: routine budget rho of sessions per epoch; cross_budget: cap on the cross-site share.")
    for c, f in (("mpc-dist", "capped_mig_md_v6s10"), ("reactive", "capped_mig_rb_v6s10")):
        rows = load(f) + load("capped_place_v6s10")
        for rho in ("1e-3", "3e-3"):
            table_equal_h(f"4g. Matched routine budget rho={rho} ({NAMES[c]}): TWO-TIER+M vs JSQ-R+GM (ref JSQ-R+GM)",
                          rows, (f"greedyr@{rho}", c), [(f"twotier@{rho}", c)])
        table_equal_h(f"4g'. Budget sweep ({NAMES[c]}, ref JSQ-R, no migration)", rows, ("jsq-rate300", c),
                      [(p, c) for p in ("greedyr@1e-3", "greedyr@3e-3", "greedyr@1e-2", "twotier@1e-3", "twotier@3e-3",
                                        "twotier@1e-2", "jsq-ewma300", "twotier")])
        common_cost(f"4g''. Common cost of the budget sweep ({NAMES[c]}, ref JSQ-R)", rows, ("jsq-rate300", c),
                    [(p, c) for p in ("greedyr@1e-3", "greedyr@3e-3", "twotier@1e-3", "twotier@3e-3", "twotier@1e-2")])
    jc = load("joint_capped_v6s10") + load("capped_place_v6s10")
    table_equal_h("4e. MPC-J at the capped site (ref MPC-E)", jc, ("jsq-ewma300", "mpc-even"),
                  [("jsq-ewma300", "joint-mpc")])
    table_equal_h("4e'. MPC-J at the capped site (ref JSQ / REACT)", jc, ("jsq", "reactive"),
                  [("jsq-ewma300", "joint-mpc"), ("jsq", "mpc-dist")])


def mixed_section():
    print("\n## 5. Mixed-capacity fleet (site 1 at 2x), equal p99, ref JSQ-R")
    for f, c in (("mixed_md_v6s10", "mpc-dist"), ("mixed_rb_v6s10", "reactive")):
        rows = load(f)
        ps = [p for p in sorted({r["policy_key"] for r in rows}) if p != "jsq-rate300"]
        equal_p99_hours(f"5a. {NAMES[c]}: saving at JSQ-R's p99 for power ratio r", rows, ("jsq-rate300", c),
                        [(p, c) for p in ps])
        table_equal_h(f"5b. {NAMES[c]}: equal instance-hours (ref JSQ-R)", rows, ("jsq-rate300", c),
                      [(p, c) for p in ps])


def other_section():
    print("\n## 6. Routine migration, lifetimes, stale views, joint planning")
    lt = load("lifetimes_v6s10", axes=("world.dwell",))
    for dw in sorted({r["policy_key"].split("|")[1] for r in lt}):
        ps = sorted({r["policy_key"] for r in lt if r["policy_key"].endswith(dw)})
        for ref in ("jsq", "jsq-rate300"):
            table_equal_h(f"6a. Lifetimes {dw} (MPC-D, ref {ref})", lt, (f"{ref}|{dw}", "mpc-dist"),
                          [(p, "mpc-dist") for p in ps if p != f"{ref}|{dw}"])
    rs = load("routine_scope_v6s10") + load("lifetimes_v6s10", axes=("world.dwell",))
    rs = [dict(r, policy_key=r["policy_key"].replace("|dwell=0.2/1800/86400", "")) for r in rs]
    table_equal_h("6b. Routine migration scope (MPC-D, default lifetimes, ref JSQ)", rs, ("jsq", "mpc-dist"),
                  [(p, "mpc-dist") for p in ("greedy@5e-4", "greedy-site@5e-4", "twotier@5e-4", "twotier-site@5e-4",
                                             "greedy-raw@5e-4", "greedyz-raw@5e-4")])
    for K in (4, 8):
        st = load(f"stale_md_k{K}_v6s10", axes=("information.report_period_s",))
        for tau in (10, 60, 300):
            ps = sorted({r["policy_key"] for r in st if r["policy_key"].endswith(f"={tau}")})
            table_equal_h(f"6c. Stale views K={K}, tau={tau} s (MPC-D, ref JSQ)", st, (f"jsq|report_period_s={tau}",
                          "mpc-dist"), [(p, "mpc-dist") for p in ps if not p.startswith("jsq|")])
    st = load("stale_rb_v6s10", axes=("information.smf", "information.report_period_s"))
    for K in (4, 8):
        for tau in (60, 300):
            sfx = f"|smf={K}|report_period_s={tau}"
            ps = sorted({r["policy_key"] for r in st if r["policy_key"].endswith(sfx)})
            table_equal_h(f"6d. Stale views K={K}, tau={tau} s (REACT, ref JSQ)", st, ("jsq" + sfx, "reactive"),
                          [(p, "reactive") for p in ps if p != "jsq" + sfx])
    jt = load("joint_v6s10") + load("count_v6s10")
    table_equal_h("6e. MPC-J, base case (ref MPC-E with the same smoothed view)", jt, ("jsq-ewma300", "mpc-even"),
                  [("jsq-ewma300", "joint-mpc")])
    table_equal_h("6e'. MPC-J, base case (ref JSQ / REACT; MPC-J executes on the smoothed view)", jt,
                  ("jsq", "reactive"), [("jsq-ewma300", "joint-mpc"), ("jsq", "mpc-even")])


def confirm_section():
    """Confirmation runs: each compared policy run once per seed at its matched target (extra/confirm.py)."""
    print("\n## 8. Confirmation runs at matched instance-hours (direct, not interpolated)\n")
    CAPR = ("jsq-rate300", "mpc-dist")
    cells = {"count_mpce": ("count_v6s10", J("mpc-even"), "count_v6s10", J("reactive")),
             "count_mpcd": ("count_v6s10", J("mpc-dist"), "count_v6s10", J("reactive")),
             "count_hpa": ("count_v6s10", J("hpa"), "count_v6s10", J("reactive")),
             "count_slow15": ("req_cooldown_v6s10", J("reactive-slow@15"), "count_v6s10", J("reactive")),
             "joint_mpcj": ("joint_v6s10", ("jsq-ewma300", "joint-mpc"), "count_v6s10", J("reactive")),
             "capped_gm1": ("capped_mig_md_v6s10", ("greedyr@1e-3", "mpc-dist"), "capped_place_v6s10", CAPR),
             "capped_gm3": ("capped_mig_md_v6s10", ("greedyr@3e-3", "mpc-dist"), "capped_place_v6s10", CAPR),
             "capped_tt1": ("capped_mig_md_v6s10", ("twotier@1e-3", "mpc-dist"), "capped_place_v6s10", CAPR),
             "capped_tt3": ("capped_mig_md_v6s10", ("twotier@3e-3", "mpc-dist"), "capped_place_v6s10", CAPR),
             "capped_ttm": ("capped_mig_md_v6s10", ("twotier@1e-2", "mpc-dist"), "capped_place_v6s10", CAPR)}
    C = {k: confirm_rows(k) for k in ("capped_gm1", "capped_gm3", "capped_tt3", "capped_ttm")}
    print(f"Direct runs: {'cluster (v6.1), paired with the cluster references' if on_cluster() else 'workstation'}.\n")
    if all(C.values()):
        jr = at_target(load("capped_place_v6s10") if on_cluster() else
                       (_opt("v6_ref_capped_jsqr") or load("capped_place_v6s10")), CAPR)     # same machine
        head_to_head("8a. Capped edge site, direct runs at JSQ-R/MPC-D's per-seed instance-hours, all axes",
                     [("TWO-TIER+M (rho 0.3 %) minus JSQ-R+GM (rho 0.1 %), each at its best budget", C["capped_tt3"],
                       C["capped_gm1"]),
                      ("TWO-TIER+M minus JSQ-R+GM, same routine budget rho = 0.3 %", C["capped_tt3"], C["capped_gm3"]),
                      ("TWO-TIER+M (rho 1 %) minus JSQ-R+GM (rho 0.1 %), different budgets", C["capped_ttm"],
                       C["capped_gm1"]),
                      ("TWO-TIER+M minus JSQ-R+GM, same routine budget rho = 0.1 %", confirm_rows("capped_tt1"),
                       C["capped_gm1"]),
                      ("JSQ-R+GM (rho 0.3 %) minus JSQ-R (no migration)", C["capped_gm3"], jr),
                      ("TWO-TIER+M (rho 0.3 %) minus JSQ-R (no migration)", C["capped_tt3"], jr),
                      ("JSQ-R+GM (rho 0.1 %) minus JSQ-R (no migration)", C["capped_gm1"], jr),
                      ("TWO-TIER+M (rho 1 %) minus JSQ-R (no migration)", C["capped_ttm"], jr)])
    LOCAL = {("count_v6s10", J("reactive")): "v6_ref_count_react", ("capped_place_v6s10", CAPR): "v6_ref_capped_jsqr"}
    print("\n### 8b. Equal-instance-hours cells, direct against interpolated\n")
    if on_cluster():
        print("Direct runs: cluster (v6.1). The paper uses the first column, cluster direct runs paired with the "
              "cluster reference (same machine). The 'workstation ref' column pairs the same cluster runs with the "
              "reference re-run on the workstation (extra/local_refs.py) and is shown only as a cross-machine check: "
              "runs are deterministic per machine but not bit-identical across machines (8c).\n")
    else:
        print("Direct runs are paired with the reference from the cluster (whose instance-hours they were matched "
              "to) and with the same reference re-run on the workstation (extra/local_refs.py): runs are "
              "deterministic per machine but not bit-identical across machines (8c).\n")
    print("| cell | direct Δp99 vs cluster ref | Δinst-h % | direct Δp99 vs workstation ref | Δinst-h % | "
          "interpolated Δp99 | direct Δmoves/sess-day | n |")
    print("|---|---|---|---|---|---|---|---|")

    def diffs(cr, rr, ref):
        d, dh, dm = [], [], []
        for r in cr:
            x = [q for q in at_target(rr, ref) if q["seed"] == r["seed"]]
            if x:
                d.append(r["p99"] - x[0]["p99"]); dh.append(100 * (r["inst_h"] / x[0]["inst_h"] - 1))
                dm.append(_moves(r) - _moves(x[0]))
        return d, dh, dm
    for k, (ef, e, rf, ref) in cells.items():
        cr = confirm_rows(k)
        if not cr:
            print(f"| {k} | (not run yet) |"); continue
        rr = load(rf)
        d, dh, dm = diffs(cr, rr, ref)
        lr = _opt(LOCAL.get((rf, ref), "-"))
        ld, ldh, _ = diffs(cr, lr, ref) if lr else ([], [], [])
        ip = F.paired(load(ef) + (rr if rf != ef else []), ref, e, "p99", seeds=SEEDS)
        print(f"| {name(e)} vs {name(ref)} | {mse(d, 2)} | {mse(dh, 2)} | {mse(ld, 2)} | {mse(ldh, 2)} | {ci(ip)} | "
              f"{np.mean(dm):+.2f} | {len(d)} |")
    print("\n### 8c. Cross-machine difference of the reference cells (workstation minus cluster, same seed and config)\n")
    print("| reference | Δp99 | s.d. of Δp99 | Δinst-h % | n |"); print("|---|---|---|---|---|")
    for (rf, ref), lf in LOCAL.items():
        lr = _opt(lf)
        if lr:
            d, dh, _ = diffs(lr, load(rf), ref)
            print(f"| {name(ref)} | {mse(d, 2)} | {np.std(d, ddof=1):.2f} | {mse(dh, 2)} | {len(d)} |")


def sens_section():
    print("\n## 7. Sensitivities (tier 4)")
    for f, axes, ctls in (("sens_delay_v6s10", ("information.usage_report_delay_s",), ("reactive", "mpc-dist")),
                          ("sens_cpu_v6s10", ("world.cpu_spread",), ("reactive", "hpa", "mpc-dist")),
                          ("sens_heavy_v6s10", ("world.heaviness_redraw_h",), ("reactive", "mpc-dist"))):
        rows = load(f, axes=axes)
        for sfx in sorted({"|" + r["policy_key"].split("|", 1)[1] for r in rows}):
            for c in ctls:
                ps = sorted({r["policy_key"] for r in rows if r["policy_key"].endswith(sfx)})
                table_equal_h(f"7. {f} {sfx}, {NAMES[c]} (ref JSQ)", rows, ("jsq" + sfx, c),
                              [(p, c) for p in ps if p != "jsq" + sfx])
            if f != "sens_heavy_v6s10":
                table_equal_h(f"7. {f} {sfx}: count controllers (JSQ, ref REACT)", rows, ("jsq" + sfx, "reactive"),
                              [("jsq" + sfx, c) for c in ctls[1:]])
    G = []
    for f, axes in (("sens_cpu_fill_v6s10", ("world.cpu_spread", "lifecycle.fill_rule")),
                    ("sens_beta_v6s10", ("world.beta", "lifecycle.fill_assist")),
                    ("sens_long_v6s10", ("lifecycle.fill_assist",)),
                    ("sens_short_lifecycle_v6s10", ("lifecycle.fill_assist",)),
                    ("sens_upfoi_02_v6s10", ()), ("sens_upfoi_00_v6s10", ()),
                    ("sens_delay_capped_v6s10", ("information.usage_report_delay_s",))):
        rows = load(f, axes=axes)
        for e in sorted({(r["policy_key"], r["ctrl_key"]) for r in rows}):
            G.append((f"{f}: {name(e)}", rows, e))
    table_target("7b. Lifecycle and index sensitivities at target 48", G)
    for f in ("sens_upfoi_02_v6s10", "sens_upfoi_00_v6s10"):
        rows = load(f)
        table_equal_h(f"7c. {f}: MPC-D vs REACT", rows, J("reactive"), [J("mpc-dist")])


def diag_section():
    """Diagnostics (tier 5): the fill ablation and the short-session classification delay."""
    print("\n## 9. Diagnostics")
    fx = load("fill_2x2_v6s10", axes=("lifecycle.fill_rule", "lifecycle.fill_pick", "information.usage_report_delay_s"))
    G = [(f"donor by {fr}, pick {pk}, d_u={d}", fx, (f"jsq|fill_rule={fr}|fill_pick={pk}|usage_report_delay_s={d}",
                                                     "reactive"))
         for d in (0, 300) for fr in ("load", "count") for pk in ("random", "heavy")]
    table_target("9a. Fill ablation: donor rule x session choice (REACT, JSQ, target 48)", G,
                 note="pick heavy = reported sessions of the heaviest types first (capped by the donor's excess load), "
                      "then random; d_u = classification and usage-report delay.")
    for d in (0, 300):
        ref = (f"jsq|fill_rule=load|fill_pick=random|usage_report_delay_s={d}", "reactive")
        table_equal_h(f"9a'. Fill ablation, d_u={d} s (equal instance-hours, ref donor by load / pick random)", fx, ref,
                      [(f"jsq|fill_rule={fr}|fill_pick={pk}|usage_report_delay_s={d}", "reactive")
                       for fr, pk in (("count", "random"), ("load", "heavy"), ("count", "heavy"))])
    sd = load("short_delay_v6s10", axes=("world.dwell", "information.usage_report_delay_s"))
    for dw in ("1/1800/86400", "0.98/1800/86400"):
        for d in (0, 300):
            sfx = f"|dwell={dw}|usage_report_delay_s={d}"
            table_equal_h(f"9b. Short sessions (dwell {dw}), d_u={d} s: TWO-TIER vs JSQ (MPC-D)", sd, ("jsq" + sfx, "mpc-dist"),
                          [("twotier" + sfx, "mpc-dist")])


AXES = {"lifetimes": ("world.dwell",), "sens_delay": ("information.usage_report_delay_s",),
        "sens_delay_capped": ("information.usage_report_delay_s",), "capped_tol": ("planners.greedy.tol",),
        "capped_xbudget_tt": ("planners.twotier.cross_budget",), "capped_xbudget_gm": ("planners.greedy.cross_budget",)}


def rev_section():
    """v6.1: identity check of unaffected cells, and the change of every routine-migration
    entry from v6 to v6.1 at target 48 (paired per seed), with the share of routine moves drawn blind."""
    if not CL61.exists():
        return
    print("\n## 10. v6.1: blind routine destinations\n")
    print("### 10a. Identity: unaffected cells rerun at the v6.1 revision on the cluster\n")
    print("| identity config | v6 file | rows compared | bit-identical (p99, peak, inst-h, moves, scale-outs) |")
    print("|---|---|---|---|")
    keyf = lambda r: (r["policy_key"], r["ctrl_key"], r["target"], r["seed"], r.get("spinup_s"))
    for idn, src in (("ident_count_v61s10", "count_v6s10"), ("ident_capped_jsqr_v61s10", "capped_place_v6s10")):
        p = CL61 / f"{idn}.json"
        if not p.exists():
            continue
        new = [r for r in json.load(open(p)) if "error" not in r]
        old = {keyf(r): r for r in load(src)}
        same = sum(all(r[k] == old[keyf(r)][k] for k in ("p99", "peak", "inst_h", "mig_total", "n_scale_out"))
                   for r in new if keyf(r) in old)
        print(f"| {idn} | {src} | {sum(keyf(r) in old for r in new)} | {same} |")
    print("\n### 10b. Routine-migration entries, v6.1 minus v6 at target 48 (paired per seed)\n")
    print("Blind share: routine moves of unreported sessions / all routine moves (v6.1 rows); cross: of the "
          "cross-site routine moves.\n")
    print("| config | entry | p99 v6 | p99 v6.1 | Δp99 | Δinst-h % | Δcross-site moves/sess-day | blind share | "
          "blind share, cross |")
    print("|---|---|---|---|---|---|---|---|---|")
    for base in sorted(V61):
        p = CL61 / f"{base}_v61s10.json"
        if not p.exists():
            continue
        ax = AXES.get(base, ())
        new, old = load(f"{base}_v6s10", axes=ax), load(f"{base}_v6s10", axes=ax, rev="v6")
        ents = sorted({(r["policy_key"], r["ctrl_key"]) for r in new
                       if (r.get("routine_blind") or [0])[0] or r.get("mig_total", {}).get("routine", 0)})
        for e in ents:
            n_, o_ = {r["seed"]: r for r in at_target(new, e)}, {r["seed"]: r for r in at_target(old, e)}
            ss = sorted(set(n_) & set(o_))
            if not ss:
                continue
            d = [n_[x]["p99"] - o_[x]["p99"] for x in ss]
            dh = [100 * (n_[x]["inst_h"] / o_[x]["inst_h"] - 1) for x in ss]
            dx = [n_[x]["mig_x_per_sess_day"]["routine"] - o_[x]["mig_x_per_sess_day"]["routine"] for x in ss]
            rt = sum(n_[x]["mig_total"]["routine"] for x in ss); rx = sum(n_[x]["mig_x_total"]["routine"] for x in ss)
            bl = [sum((n_[x].get("routine_blind") or [0, 0])[i] for x in ss) for i in (0, 1)]
            print(f"| {base} | {name(e)} | {np.mean([o_[x]['p99'] for x in ss]):.1f} | "
                  f"{np.mean([n_[x]['p99'] for x in ss]):.1f} | {mse(d, 2)} | {mse(dh, 2)} | {mse(dx, 3)} | "
                  f"{bl[0] / max(rt, 1):.3f} | {bl[1] / max(rx, 1):.3f} |")


def fill_extra_section():
    """Workstation diagnostics of the fill session choice (not cluster runs): lightest-first against the random draw
    (extra/light_fill.py, ten seeds, same target) and the seed-1 per-UPF trace (extra/fill_trace.py)."""
    pl, pt = WS / "v6_fill_light.json", WS / "v6_fill_trace.json"
    if not (pl.exists() or pt.exists()):
        return
    print("\n## 11. Fill session choice: lightest first and the fill trace (workstation)\n")
    if pl.exists():
        d = json.load(open(pl))
        by = {(r["variant"], r["seed"]): r for r in d["rows"]}
        mv = lambda r: sum(r["mig_per_sess_day"].values())
        print("### 11a. Fill by load / count, session choice vs the random draw at the same d_u (JSQ, REACT, "
              "target 48, same target, paired seeds; all runs on the workstation)\n")
        print("| variant | p99 | Δp99 | Δinst-h % | moves/sess-day | Δmoves/sess-day | Δscale-outs | n |")
        print("|---|---|---|---|---|---|---|---|")
        for key in sorted({k for k, _ in by}):
            du = key.rsplit("_d", 1)[1]; ref = f"load_random_d{du}"
            ss = [x for x in SEEDS if (key, x) in by and (ref, x) in by]
            if not ss or key == ref:
                continue
            a_, r_ = [by[(key, x)] for x in ss], [by[(ref, x)] for x in ss]
            print(f"| {key} | {np.mean([x['p99'] for x in a_]):.1f} | {mse([x['p99'] - y['p99'] for x, y in zip(a_, r_)], 2)} | "
                  f"{mse([100 * (x['inst_h'] / y['inst_h'] - 1) for x, y in zip(a_, r_)], 2)} | "
                  f"{np.mean([mv(x) for x in a_]):.2f} | {mse([mv(x) - mv(y) for x, y in zip(a_, r_)], 2)} | "
                  f"{mse([x['n_scale_out'] - y['n_scale_out'] for x, y in zip(a_, r_)], 0)} | {len(ss)} |")
    if pt.exists():
        d = json.load(open(pt))
        print(f"\n### 11b. Fill trace, seed {d['seed']} (top 1 % of epoch-sampled worst-UPF values; diagnostic, "
              "not a ten-seed estimate)\n")
        print("| variant | p99 | worst UPF entered service <= 1 h / 3 h | excess over site mean: sessions | "
              "session term | mean-traffic term | burst | heavy share |")
        print("|---|---|---|---|---|---|---|---|")
        for k, v in d["variants"].items():
            t = v["tail"]; e = t["excess"]; w_ = t["share_entered_within_h"]
            print(f"| {k} | {v['kpis']['p99']:.1f} | {w_['1']:.2f} / {w_['3']:.2f} | {e['n']:+.0f} | "
                  f"{e['l_sess']:+.1f} | {e['l_mean']:+.1f} | {e['l_burst']:+.1f} | {e['heavy_share']:+.3f} |")


# ---------------------------------------------------------------------------------------------------- v6.2
CL62 = ROOT / "cluster" / "outputs" / "paper2" / "v6_2"
V62_REF = "JSQ-R"
V62_CELLS = (("gm1", "JSQ-R+GM 0.1%"), ("tt3", "TWO-TIER+M 0.3%"), ("slot", "JSQ-SLOT"),
             ("slot_gm1", "JSQ-SLOT+GM 0.1%"), ("slot_so", "JSQ-SLOT, evacuation within the site"))
V62_PAIRS = (("tt3", "gm1"), ("slot", "gm1"), ("slot", "tt3"), ("slot_gm1", "slot"), ("slot_so", "slot"),
             ("slot_so", "gm1"))


def v62_cells():
    """{cell: {seed: row}} of the v6.2 direct runs at the capped edge site (MPC-D): the JSQ-R reference at target 48
    and each cell rerun at the target that matches the reference's instance-hours (v6_2/extra/confirm.py)."""
    if not (CL62 / "capped_jsqr_v62s10.json").exists():
        return {}
    out = {V62_REF: {r["seed"]: r for r in json.load(open(CL62 / "capped_jsqr_v62s10.json"))
                     if "error" not in r and r["target"] == T}}
    for k, _ in V62_CELLS:
        f = CL62 / f"confirm_{k}_v62s10.json"
        if f.exists():
            out[k] = {r["seed"]: r for r in json.load(open(f)) if "error" not in r}
    return out


V62_Q = (("p99", lambda r: r["p99"], 2), ("peak", lambda r: r["peak"], 2),
         ("exposure, % points", lambda r: 100 * r["qos_viol"], 2),
         ("moves/sess-day", lambda r: sum(r["mig_per_sess_day"].values()), 2),
         ("cross-site moves/sess-day", lambda r: sum(r["mig_x_per_sess_day"].values()), 3),
         ("scale-outs", lambda r: r["n_scale_out"], 0), ("inst-h", lambda r: r["inst_h"], 1),
         ("throughput above capacity, % of time", lambda r: 100 * r["sat_time"], 2))


def v62_diff(C, a, b, q):
    """Seed-paired differences a - b of the quantity named q: (mean, half-width, n)."""
    f = dict((n, g) for n, g, _ in V62_Q)[q]
    ss = sorted(set(C[a]) & set(C[b]))
    d = [f(C[a][s]) - f(C[b][s]) for s in ss]
    return float(np.mean(d)), half(d), len(ss)


def v62_section():
    C = v62_cells()
    if not C:
        return
    lab = dict(V62_CELLS, **{V62_REF: "JSQ-R (reference, target 48)"})
    print("\n## 12. v6.2: slot-aware placement at the capped edge site (direct runs at JSQ-R's instance-hours)\n")
    print("Site 0 at 8 slots, MPC-D, full-migration lifecycle unless stated. Each cell is rerun at the target whose "
          "instance-hours match the JSQ-R reference's at target 48 in that seed (`v6_2/extra/confirm.py`); the "
          "differences are seed-paired, ± is the 95 % t half-width. JSQ-SLOT ranks the sites by load per usable "
          "UPF slot, then takes the least loaded UPF of the site (rate-smoothed view). The capped-site numbers in "
          "the paper's Sec. VII-D come from this section; section 4 holds the earlier sweeps of the same site.\n")
    print("### 12a. Each cell\n")
    print("| cell | n | " + " | ".join(n for n, _, _ in V62_Q) + " |")
    print("|---|---|" + "---|" * len(V62_Q))
    for k in (V62_REF,) + tuple(k for k, _ in V62_CELLS):
        if k in C:
            print(f"| {lab[k]} | {len(C[k])} | " + " | ".join(f"{np.mean([g(r) for r in C[k].values()]):.{dg}f}"
                                                              for _, g, dg in V62_Q) + " |")
    print("\n### 12b. Against the JSQ-R reference (paired)\n")
    print("| cell | n | " + " | ".join("Δ " + n for n, _, _ in V62_Q) + " |")
    print("|---|---|" + "---|" * len(V62_Q))
    for k, _ in V62_CELLS:
        if k in C:
            ds = [v62_diff(C, k, V62_REF, n) for n, _, _ in V62_Q]
            print(f"| {lab[k]} | {ds[0][2]} | " + " | ".join(f"{m:+.{dg}f} ± {h:.{dg}f}" for (m, h, _), (_, _, dg)
                                                              in zip(ds, V62_Q)) + " |")
    print("\n### 12c. Head to head (paired; first minus second). p99: 'equivalent' only if the interval lies "
          "inside ±2 points\n")
    print("| pair | n | " + " | ".join("Δ " + n for n, _, _ in V62_Q) + " | p99 verdict |")
    print("|---|---|" + "---|" * (len(V62_Q) + 1))
    for a, b in V62_PAIRS:
        if a in C and b in C:
            ds = [v62_diff(C, a, b, n) for n, _, _ in V62_Q]
            m, h, _ = ds[0]
            verdict = "equivalent" if abs(m) + h < 2 else ("resolved" if abs(m) > h else "unresolved")
            print(f"| {lab[a]} − {lab[b]} | {ds[0][2]} | " + " | ".join(f"{m_:+.{dg}f} ± {h_:.{dg}f}" for (m_, h_, _), (_, _, dg)
                                                                       in zip(ds, V62_Q)) + f" | {verdict} |")


def saturation_section():
    """The load score against a physical limit: share of time with some UPF's throughput above its capacity."""
    cells = (("count_v6s10", ("jsq", "reactive"), "full-migration lifecycle, REACT"),
             ("count_v6s10", ("jsq", "mpc-dist"), "full-migration lifecycle, MPC-D"),
             ("lifecycle_nofill_v6s10", ("jsq", "reactive"), "no fill, REACT"),
             ("lifecycle_nofill_v6s10", ("jsq", "mpc-dist"), "no fill, MPC-D"),
             ("lifecycle_release_v6s10", ("jsq", "reactive"), "fill-assist, evacuation by re-establishment after a 1 h drain, REACT"),
             ("standards_v6s10", ("jsq", "reactive"), "standards-only, REACT"),
             ("standards_fill_v6s10", ("jsq", "reactive"), "fill by re-establishment, REACT"))
    print("\n## 13. Throughput above capacity (a physical limit beside the load score)\n")
    print("Share of the measured time in which at least one UPF's throughput exceeds its throughput capacity "
          "(`sat_time`), and share of (UPF, step) pairs with UpfOI above 100 (`over100`); target 48, uncapped sites. "
          "The session term is not recorded separately. Capped site: section 12.\n")
    print("| cell | n | p99 | throughput above capacity, % of time | UpfOI > 100, % of UPF-steps |")
    print("|---|---|---|---|---|")
    for f, e, label in cells:
        rr = at_target(load(f), e)
        if rr:
            print(f"| {label} | {len(rr)} | {np.mean([r['p99'] for r in rr]):.1f} | "
                  f"{mse([100 * r['sat_time'] for r in rr], 2)} | {mse([100 * r['over100'] for r in rr], 3)} |")



def main():
    print("# Paper 2, v6 results (generated by `python docs/analysis/paper2/v6.py`)\n")
    print(__doc__.split("\n\n", 2)[2])
    for f in (count_section, lifecycle_section, spread_section, required_section, capped_section, mixed_section, other_section,
              sens_section, diag_section, confirm_section, rev_section, fill_extra_section, v62_section,
              saturation_section):
        f()


if __name__ == "__main__":
    main()
