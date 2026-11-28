"""Parameter table (paper2 Table VIII) generated from the resolved configs, so the paper cannot drift from what ran.

    python docs/analysis/paper2/params_table.py BASE.yaml [--vary CONFIG.yaml ...] [--format typst|md]

Values come from BASE (defaults + base file). Every config passed with --vary is compared with BASE; a parameter it
sets differently (or sweeps) is listed after the base value as "label: value".
"""
from __future__ import annotations

import argparse
import sys

from upfsim import config as C

CITE = {"spinup": "@hao", "profile": "@bulut @peng @garcia", "dwell": "@meng @lutu", "sigma_h": "@jin", "hpa": "@hpa"}


def _num(x):
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return f"${x:g}$" if isinstance(x, (int, float)) else str(x)


def _h(s):
    return f"${s / 3600:g}$ h" if s % 3600 == 0 else f"${s / 60:g}$ min"


def _values(cfg, path):
    """Values a config gives a dotted path: the swept list if swept, else the single value."""
    sw = cfg.get("sweep", {})
    if path in sw:
        return list(sw[path])
    if path.startswith("sweep."):
        return list(sw.get(path[6:], []))
    return [C.get(cfg, path)]


# (section, symbol, meaning, paths, value formatter(cfg) -> str, cite key)
def rows():
    f = lambda p: (lambda c: ", ".join(_num(v) for v in _values(c, p)))
    return [
        ("Time and topology", "$Delta$, $delta t$", "control epoch; simulation step", ["time.epoch_s", "time.dt_s"],
         lambda c: f"{_num(c['time']['epoch_s'])} s; {_num(c['time']['dt_s'])} s", None),
        (None, "$L$", "UPF spin-up", ["sweep.spinup_s"], lambda c: ", ".join(_h(v) for v in c["sweep"]["spinup_s"]), "spinup"),
        (None, "--", "warm-up (incl. forecaster training); measured span; seeds", ["time.warmup_h", "time.measure_h", "seeds"],
         lambda c: f"{_num(c['time']['warmup_h'])} h; {_num(c['time']['measure_h'])} h; "
                   f"${min(c['seeds'])}$–${max(c['seeds'])}$", None),
        (None, "$S$, $m_s^max$", "sites; UPF slots per site", ["world.site_weights", "world.slots_per_site", "world.site_slots"],
         lambda c: f"{_num(len(c['world']['site_weights']))}; {_num(c['world']['slots_per_site'])}", None),
        (None, "$s_j^max$, $t_j^max$", "UPF session and throughput capacity", ["world.cap_basis", "world.util", "world.sess_per_upf", "world.cap_factor"],
         lambda c: f"{_num(c['world']['cap_basis'])} UPFs per site carry mean load at {_num(100 * c['world']['util'])}%; "
                   f"${c['world']['sess_per_upf'] / 1000:g}$k sessions per UPF at mean", None),
        ("Load and demand", "$w_s$, $w_t$", "UpfOI weights", ["upfoi.w_s", "upfoi.w_t"],
         lambda c: f"{_num(c['upfoi']['w_s'])}, {_num(c['upfoi']['w_t'])}", None),
        (None, "--", "critical-session QoS threshold (UpfOI)", ["measure.qos_threshold"], f("measure.qos_threshold"), None),
        (None, "$i$", "classes (per site)", ["world.classes"],
         lambda c: ", ".join(k["name"] for k in c["world"]["classes"]) + "; eligibility "
                   + ", ".join(sorted({k["eligibility"] for k in c["world"]["classes"]})), None),
        (None, "$R$, $beta$", "daily peak-to-trough; share of the log-swing in session count", ["world.peak_trough", "world.beta"],
         lambda c: f"{_num(c['world']['peak_trough'])}; {_num(c['world']['beta'])}", "profile"),
        (None, "$q_b$, $H_b$", "lifetime branches: short share; short, long mean", ["world.dwell"],
         lambda c: f"{_num(c['world']['dwell'][0])}; {_h(c['world']['dwell'][1])}, {_h(c['world']['dwell'][2])}", "dwell"),
        (None, "$sigma_h$", "per-session heaviness (log-normal); type shares", ["world.sigma_h", "world.heaviness_probs"],
         lambda c: f"{_num(c['world']['sigma_h'])}; " + ", ".join(_num(p) for p in c["world"]["heaviness_probs"]), "sigma_h"),
        (None, "--", "activity noise (OU, log space): slow; fast; locality corr.", ["world.noise"],
         lambda c: (lambda n: f"$tau = {n['tau_slow_s'] / 3600:.1f}$ h, sd ${n['sd_slow']:g}$; "
                              f"${n['tau_fast_s']:g}$ s, sd ${n['sd_fast']:g}$; ${n['rho_loc']:g}$")(c["world"]["noise"])
                   if c["world"]["noise"] else "none", None),
        (None, "--", "rush (unannounced): site, multiplier; window; ramp", ["rush.site_factor", "rush.window_h", "rush.ramp_min"],
         lambda c: f"site {_num(c['rush']['site_factor'][0])}, {_num(c['rush']['site_factor'][1])}$times$; "
                   f"{_num(c['rush']['window_h'][0])}–{_num(c['rush']['window_h'][1])} h; ramp {_num(c['rush']['ramp_min'])} min", None),
        ("Information, lifecycle and migration", "--", "information; usage-report delay; report error",
         ["information.mode", "information.usage_report_delay_s", "information.obs_err"],
         lambda c: f"{c['information']['mode']}; {_num(c['information']['usage_report_delay_s'])} s; "
                   f"{_num(c['information']['obs_err'])}", None),
        (None, "$K$, $tau$", "SMFs per pool; load-report period (s, 0 = every step)", ["information.smf", "information.report_period_s"],
         lambda c: f"{_num(c['information']['smf'])}; {_num(c['information']['report_period_s'])}", None),
        (None, "--", "smoothed-view time constant", ["planners.view_tau_s"], lambda c: f"{_num(c['planners']['view_tau_s'])} s", None),
        (None, "$mu$", "migration rate limit per source UPF (sessions/s); region-wide", ["lifecycle.mu", "lifecycle.mu_global"],
         lambda c: f"{_num(c['lifecycle']['mu'])}; " + (_num(c['lifecycle']['mu_global']) if c['lifecycle']['mu_global'] else "none"), None),
        (None, "$T_d$", "drain before evacuation or release (min)", ["lifecycle.drain_min"], f("lifecycle.drain_min"), None),
        (None, "--", "fill-assist; fill tolerance; evacuation headroom target", ["lifecycle.fill_assist", "lifecycle.fill_tol", "lifecycle.headroom_target"],
         lambda c: f"{_num(c['lifecycle']['fill_assist'])}; {_num(c['lifecycle']['fill_tol'])}; {_num(c['lifecycle']['headroom_target'])}", None),
        (None, "--", "evacuation scope", ["lifecycle.evac_scope"], f("lifecycle.evac_scope"), None),
        (None, "$lambda_\"ch\"$, $delta$, $epsilon$", "TWO-TIER: churn weight; risk slack; balance weight",
         ["planners.twotier.lam_churn", "planners.twotier.delta", "planners.twotier.eps"],
         lambda c: f"{_num(c['planners']['twotier']['lam_churn'])}; {_num(c['planners']['twotier']['delta'])}; "
                   f"{_num(c['planners']['twotier']['eps'])}", None),
        (None, "--", "greedy migration tolerance (UpfOI)", ["planners.greedy.tol"], f("planners.greedy.tol"), None),
        ("Controllers", "$theta$", "count target (UpfOI)", ["sweep.target"], f("sweep.target"), None),
        (None, "--", "UPFs serving per site at the start", ["controllers.start_per_site"], f("controllers.start_per_site"), None),
        (None, "$w_\"over\"$, $lambda_\"inst\"$, $lambda_\"sw\"$, $lambda_\"mig\"$", "MPC-D weights (per 1000 sessions for $lambda_\"mig\"$)",
         ["controllers.mpc_dist"], lambda c: ", ".join(_num(c["controllers"]["mpc_dist"][k]) for k in ("w_over", "lam_inst", "lam_switch", "lam_mig")), None),
        (None, "$H$", "MPC horizon: MPC-D; MPC-E, MPC-J (epochs + coarse tail)", ["controllers.mpc_dist", "controllers.mpc_even"],
         lambda c: f"{_num(c['controllers']['mpc_dist']['horizon_epochs'])}; {_num(c['controllers']['mpc_even']['horizon_epochs'])} "
                   f"$+$ {_num(c['controllers']['mpc_dist']['tail_h'])} h in {_num(c['controllers']['mpc_dist']['block_min'])} min blocks", None),
        (None, "$z$", "risk quantile (TWO-TIER, JSQ-RISK, risk-aware migration)", ["planners.risk_z"], f("planners.risk_z"), None),
        (None, "--", "HPA tolerance; scale-down window (epochs)", ["controllers.hpa"],
         lambda c: f"{_num(100 * c['controllers']['hpa']['tolerance'])}%; {_num(c['controllers']['hpa']['window_epochs'])}", "hpa"),
        (None, "--", "forecaster: daily harmonics, AR order, window (days)", ["controllers.forecaster"],
         lambda c: f"{_num(c['controllers']['forecaster']['harmonics'])}, AR({_num(c['controllers']['forecaster']['ar_order'])}), "
                   f"{_num(c['controllers']['forecaster']['window_days'])}", None),
    ]


def variations(base, others, paths):
    out = []
    for o in others:
        diffs = []
        for p in paths:
            try:
                vb, vo = _values(base, p), _values(o, p)
            except KeyError:
                continue
            if vb != vo:
                diffs.append(", ".join(_num(v) if not isinstance(v, (list, dict)) else str(v) for v in vo))
        if diffs:
            out.append(f"{o.get('label') or o['name']}: {'; '.join(diffs)}")
    return out


def _old_view(cfg):
    """The paper's table is written against the old `world` / `rush` names: rebuild them from the traffic and
    topology sections, so the table renders from the converted configs."""
    from upfsim.topology import resolve
    tr, tp = cfg["traffic"], resolve(cfg["topology"])
    slots = [st["slots"] for st in tp["sites"]]; pool = max(slots); S = len(slots)
    cap = tp["capacity"]; lt, hv, pr = tr["lifetime"], tr["heaviness"], tr["profile"]
    kinds = {None: "region", 8: "neigh", 2: "edge"}
    classes = [dict({k: v for k, v in c.items() if k not in ("max_latency_ms", "pinned")},
                    eligibility="pinned" if c.get("pinned") else kinds.get(c.get("max_latency_ms"), "region"))
               for c in tr["session_types"]]
    world = dict(slots_per_site=pool, site_slots=None if all(x == pool for x in slots) else slots,
                 cap_factor=cap["factor"], util=cap["util"], cap_basis=cap["cap_basis"],
                 sess_per_upf=tr["total_sessions"] / (S * cap["cap_basis"]), beta=pr["beta"],
                 peak_trough=pr["peak_trough"], dwell=[lt["short_share"], lt["short_mean_s"], lt["long_mean_s"]],
                 sigma_h=hv["sigma"], heaviness_probs=hv["probs"], heaviness_redraw_h=hv.get("redraw_h"),
                 noise=tr["noise"], site_types=[l["type"] for l in tr["localities"]],
                 site_weights=[l["weight"] for l in tr["localities"]], classes=classes, cpu_spread=tr.get("cpu_spread", 1.0))
    ev = (tr.get("events") or [None])[0]
    names = [l["name"] for l in tr["localities"]]
    rush = dict(site_factor=[names.index(ev["locality"]) if isinstance(ev["locality"], str) else ev["locality"], ev["factor"]],
                window_h=ev["window_h"], ramp_min=ev.get("ramp_min", 0.0)) if ev else dict(site_factor=None, window_h=None, ramp_min=0.0)
    out = {**cfg, "world": world, "rush": rush}
    sw = dict(cfg.get("sweep", {}))                            # swept new paths, under the old names the table knows
    for new, old in (("topology.capacity.factor", "world.cap_factor"), ("traffic.profile.beta", "world.beta"),
                     ("traffic.cpu_spread", "world.cpu_spread"), ("traffic.heaviness.redraw_h", "world.heaviness_redraw_h"),
                     ("traffic.events.0.ramp_min", "rush.ramp_min")):
        if new in sw:
            sw[old] = sw.pop(new)
    if "traffic.lifetime.short_share" in sw:
        sw["world.dwell"] = [[q, lt["short_mean_s"], lt["long_mean_s"]] for q in sw.pop("traffic.lifetime.short_share")]
    out["sweep"] = sw
    return out


def table(base_path, vary=(), fmt="typst"):
    base = _old_view(C.load(base_path))
    others = [_old_view(C.load(p)) for p in vary]
    lines = []
    for sec, sym, meaning, paths, fmtr, cite in rows():
        if sec and fmt == "typst":
            lines.append(f"    table.cell(colspan: 3)[#emph[{sec}]],")
        elif sec:
            lines.append(f"| **{sec}** | | |")
        val = fmtr(base) + (f" {CITE[cite]}" if cite and fmt == "typst" else "")
        var = variations(base, others, paths)
        if var:
            val += " (" + "; ".join(var) + ")"
        if fmt == "typst":
            lines.append(f"    [{sym}], [{meaning}], [{val}],")
        else:
            lines.append(f"| {sym} | {meaning} | {val} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("base"); p.add_argument("--vary", nargs="*", default=[])
    p.add_argument("--format", choices=["typst", "md"], default="typst")
    a = p.parse_args(argv)
    print(table(a.base, a.vary, a.format))
    return 0


if __name__ == "__main__":
    sys.exit(main())
