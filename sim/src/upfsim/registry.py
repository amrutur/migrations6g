"""Policy and controller keys used in configs (the names in paper2's Table II map to these keys).

Placement keys (`policy`):
  static, jsq, jsq-sess, jsq-ewma60, jsq-ewma300 (JSQ-S), jsq-rate300 (JSQ-R), p2c, p2c-ewma300 (P2C-S),
  p2c-rate300 (P2C-R), jsq-risk, jsq-risk-rate300, jwq (shares by the standard SMF rule), jwq-wr (v4: weighted
  random), twotier, twotier-fit, jsq+mig, jsq-cap, jsq-cap-rate300 (largest absolute spare capacity),
  jsq-cap-risk, jsq-cap-risk-rate300
  '<base>@<budget>' adds routine migration with a per-epoch budget (fraction of sessions):
    greedy (JSQ-S+GM), greedy-site, greedyr (JSQ-R+GM), greedyr-site, greedy-raw (JSQ+GM),
    greedyz / greedyz-site / greedyz-raw (risk-aware: sources and receivers ranked by mean + 2.33 sd),
    twotier (TWO-TIER+M), twotier-site (cross-site forbidden), twotier-x<lam> (cross-site moves cost lam extra),
    twotier-h<H> / twotier-fit<H> (TWO-TIER+M looking ahead to H hours, at offsets 0, H/4, H/2, H, from the known
    calendar or from the planner's own fitted forecaster); any twotier key + '-wr' before '@' executes the shares by
    weighted random selection (Taiji-style) instead of deficit tracking
Count keys (`controller`):
  reactive (REACT), reactive+m, hpa, hpa+m, mpc-even (MPC-E), mpc-dist (MPC-D), mpc-dist+m, mpc-dist@<lam_mig>,
  ratchet (RATCHET), reactive-slow@<epochs> (SLOW-xh), joint-mpc (MPC-J: places and counts; the policy is ignored)
"""
from __future__ import annotations

from .count import HPA, MPCCount, MPCDist, Reactive, SlowIn, WithMargin
from .forecast import CalendarModel, FittedModel
from .joint_mpc import JointMPC
from .placement import JSQ, JWQ, P2C, GreedyMig, JSQCap, JSQRisk, JSQSess, JSQSmooth, Static, TwoTier, two_tier_fit

VIEW_TAU = 300.0                 # defaults; a config's planners / controllers sections override them
LAM_MIG = 0.2

PLANNER_DEFAULTS = dict(view_tau_s=VIEW_TAU, risk_z=2.33,
                        twotier=dict(v_load=1.0, lam_churn=0.2, delta=0.5, eps=0.05, lookahead_h=[0.0, 1.0, 2.0],
                                     cross_budget=None,
                                     qp_solver="CLARABEL", sparse=False),
                        greedy=dict(tol=2.0, cross_budget=None), jwq=dict(horizon_epochs=1, tie=1e-3))
# (constructor-level defaults reproduce v4; sim/configs/defaults.yaml sets the v5 values)
CONTROLLER_DEFAULTS = dict(
    start_per_site=4, hpa=dict(tolerance=0.1, window_epochs=5), margin=dict(q=0.9, window_epochs=60),
    mpc_even=dict(horizon_epochs=8, w_over=10.0, lam_inst=0.25, lam_switch=1.0, tail_h=6.0, block_min=15.0),
    mpc_dist=dict(horizon_epochs=60, w_over=10.0, lam_inst=0.25, lam_switch=1.0, lam_mig=LAM_MIG, tail_h=6.0,
                  block_min=15.0),
    mpc_joint=dict(horizon_epochs=8, w_over=10.0, lam_inst=0.25, lam_switch=1.0, tail_h=6.0, block_min=15.0,
                   tie=1e-2))


def _merge(d, o):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
    for k, v in (o or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def smoothed(p, tau=VIEW_TAU, mode="total"):
    """mode 'total': EWMA of the whole throughput term; 'rate': EWMA of the per-session throughput term x exact
    session count."""
    p.view_tau, p.view_mode = tau, mode
    p.name = p.name + f"~{'r' if mode == 'rate' else ''}{tau:g}"
    return p


def make_policy(key, planners=None):
    """Placement for a key (see the module docstring); `planners` = the config's planners section."""
    P = _merge(PLANNER_DEFAULTS, planners)
    vt, z, tt, gr, jw = P["view_tau_s"], P["risk_z"], P["twotier"], P["greedy"], P["jwq"]
    S = lambda p, mode="total": smoothed(p, vt, mode)
    tkw = dict(z=z, lam_churn=tt["lam_churn"], delta=tt["delta"], eps=tt["eps"],
               cross_budget=tt["cross_budget"], qp_solver=tt["qp_solver"], sparse=tt["sparse"])
    TT = lambda **kw: TwoTier(Vpen=tt["v_load"], **tkw, **kw)
    GM = lambda b, **kw: GreedyMig(budget=b, tol=gr["tol"], cross_budget=gr["cross_budget"], **kw)
    table = {
        "jsq": JSQ, "static": Static, "p2c": P2C, "jsq-sess": JSQSess,
        "jsq-ewma60": lambda: JSQSmooth(60.0), "jsq-ewma300": lambda: JSQSmooth(vt),
        "jsq-rate300": lambda: JSQSmooth(vt, "rate"), "p2c-ewma300": lambda: S(P2C()),
        "p2c-rate300": lambda: S(P2C(), "rate"),
        "jwq": lambda: JWQ(jw["horizon_epochs"], tie=jw["tie"]),
        "jwq-wr": lambda: JWQ(jw["horizon_epochs"], tie=jw["tie"], weighted_random=True),
        "twotier": lambda: TT(), "jsq+mig": lambda: GM(0.002),
        "twotier-fit": lambda: two_tier_fit(tuple(tt["lookahead_h"]), Vpen=tt["v_load"], **tkw),
        "jsq-risk": lambda: JSQRisk(z), "jsq-risk-rate300": lambda: JSQRisk(z, view_tau=vt, view_mode="rate"),
        "jsq-cap": lambda: JSQCap(), "jsq-cap-rate300": lambda: JSQCap(vt, "rate"),
        "jsq-cap-risk": lambda: JSQRisk(z, score="absolute_headroom"),
        "jsq-cap-risk-rate300": lambda: JSQRisk(z, view_tau=vt, view_mode="rate", score="absolute_headroom"),
    }
    if key.startswith("away") and "_" in key:
        # the same policy with a preference for near sites: away<b>_<key> adds b UpfOI points per ms of extra
        # data-plane latency over the home site to a UPF's score (SMFConfig.away_bias)
        head, rest = key.split("_", 1)
        pl = make_policy(rest, planners)
        pl.smf = pl.smf.with_(away_bias=float(head[4:])); pl.name = head + "_" + pl.name
        return pl
    if key.startswith("slot_"):
        # the same policy with new sessions sent to the site with the least load per usable slot (SMFConfig.score)
        pl = make_policy(key[5:], planners)
        pl.smf = pl.smf.with_(score="site_slot"); pl.name = "slot_" + pl.name
        return pl
    if "@" in key and key.split("@")[0].startswith("twotier") and key.split("@")[0].endswith("-wr"):
        # Taiji-style execution: the SMFs draw each new session's UPF at random by the planned shares
        # (stateless weighted selection, no deficits and no load term) instead of the standard deficit rule
        pl = make_policy(key.replace("-wr@", "@"), planners)
        pl.smf = pl.smf.with_(selection="weighted_random"); pl.name += "[wr]"
        return pl
    if "@" in key:
        base, b = key.split("@"); b = float(b)
        mig = {"greedy": lambda: S(GM(b)), "greedy-site": lambda: S(GM(b, scope="site")),
               "greedyr": lambda: S(GM(b), "rate"), "greedy-raw": lambda: GM(b),
               "greedyr-site": lambda: S(GM(b, scope="site"), "rate"),
               "greedyz": lambda: S(GM(b, z=z), "rate"), "greedyz-site": lambda: S(GM(b, z=z, scope="site"), "rate"),
               "greedyz-raw": lambda: GM(b, z=z)}
        if base in mig:
            return mig[base]()
        if base == "twotier":
            p = TT(mig=b); p.name += f"@{b:g}"; return p
        if base == "twotier-site":
            p = TT(mig=b, cross="forbid"); p.name += f"[site]@{b:g}"; return p
        if base.startswith("twotier-h") or base.startswith("twotier-fit"):
            # look-ahead over offsets 0, H/4, H/2, H hours: risk at each offset from the known calendar (-h) or
            # the planner's own fitted forecaster (-fit); the plan (split + moves) must hold at every offset
            fit = base.startswith("twotier-fit"); H = float(base[len("twotier-fit" if fit else "twotier-h"):])
            offs = (0.0, H / 4, H / 2, H)
            if fit:
                pl = two_tier_fit(offs, Vpen=tt["v_load"], mig=b, **tkw); pl.name += f"@{b:g}"; return pl
            p = TT(mig=b, horizon=tuple(h * 3600.0 for h in offs)); p.name += f"+cal@{b:g}"; return p
        if base.startswith("twotier-x"):
            lam = float(base[len("twotier-x"):])
            p = TT(mig=b, lam_cross=lam); p.name += f"[x{lam:g}]@{b:g}"; return p
        raise KeyError(f"unknown placement key {key!r}")
    if key not in table:
        raise KeyError(f"unknown placement key {key!r}")
    return table[key]()


PLACE = {k: (lambda k=k: make_policy(k)) for k in (
    "jsq", "static", "p2c", "jsq-sess", "jsq-ewma60", "jsq-ewma300", "jsq-rate300", "p2c-ewma300", "p2c-rate300",
    "jwq", "jwq-wr", "twotier", "jsq+mig", "twotier-fit", "jsq-risk", "jsq-risk-rate300", "jsq-cap",
    "jsq-cap-rate300", "jsq-cap-risk", "jsq-cap-risk-rate300")}


def make_model(controllers, world):
    """The MPCs' demand model: fitted online (forecaster parameters from the config) or the calendar oracle."""
    c = controllers or {}
    if c.get("model", "fit") == "cal":
        return CalendarModel(world)
    f = {**dict(harmonics=3, ar_order=12, window_days=2.0, min_train_days=1.0), **(c.get("forecaster") or {})}
    return FittedModel(harmonics=f["harmonics"], p=f["ar_order"], window_days=f["window_days"],
                       min_train_days=f["min_train_days"])


def make_controller(key, target, spinup, model, slots, controllers=None):
    """Count controller for a key; `model` is the MPCs' demand model, `slots` the UPF slots per site, `controllers`
    the config's controllers section."""
    C = _merge(CONTROLLER_DEFAULTS, {k: v for k, v in (controllers or {}).items() if k in CONTROLLER_DEFAULTS})
    st, hp, mg = C["start_per_site"], C["hpa"], C["margin"]
    me, md = C["mpc_even"], C["mpc_dist"]
    REACT = lambda: Reactive(target, start=st)
    HPA_ = lambda: HPA(target, tol=hp["tolerance"], window=hp["window_epochs"], start=st)
    M_ = lambda c: WithMargin(c, q=mg["q"], window=mg["window_epochs"])
    MD = lambda lam, q: MPCDist(target, H=md["horizon_epochs"], spinup=spinup, w_over=md["w_over"],
                                lam_inst=md["lam_inst"], lam_switch=md["lam_switch"], lam_mig=lam, slots=slots,
                                start=st, margin_q=q, window=mg["window_epochs"], tail_h=md["tail_h"], model=model,
                                block_min=md["block_min"])
    simple = {
        "reactive": REACT, "reactive+m": lambda: M_(REACT()), "hpa": HPA_, "hpa+m": lambda: M_(HPA_()),
        "mpc-even": lambda: MPCCount(target, H=me["horizon_epochs"], spinup=spinup, w_over=me["w_over"],
                                     lam_inst=me["lam_inst"], lam_switch=me["lam_switch"], slots=slots, start=st,
                                     tail_h=me["tail_h"], model=model, block_min=me["block_min"]),
        "mpc-dist": lambda: MD(md["lam_mig"], None),
        "mpc-dist+m": lambda: MD(md["lam_mig"], mg["q"]),
        "ratchet": lambda: SlowIn(target, start=st),
    }
    if key in simple:
        return simple[key]()
    if key.startswith("reactive-slow@"):
        return SlowIn(target, int(key.split("@")[1]), start=st)
    if key.startswith("mpc-dist@"):
        return MD(float(key.split("@")[1]), None)
    raise KeyError(f"unknown controller key {key!r}")


def make_joint(target, spinup, model, slots, controllers=None):
    """MPC-J (counts and site shares)."""
    C = _merge(CONTROLLER_DEFAULTS, {k: v for k, v in (controllers or {}).items() if k in CONTROLLER_DEFAULTS})
    mj = C["mpc_joint"]
    return JointMPC(target, H=mj["horizon_epochs"], spinup=spinup, w_over=mj["w_over"], lam_inst=mj["lam_inst"],
                    lam_switch=mj["lam_switch"], slots=slots, start=C["start_per_site"], tail_h=mj["tail_h"],
                    model=model, tie=mj["tie"], block_min=mj["block_min"])
