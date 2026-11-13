"""Select MPC weights from a tuning sweep: per-seed paired p99 at the reference's own instance-hours (target 48).

    python -m upfsim.analysis.tuning REF.json TUNE.json [TUNE.json ...] [--ref-ctrl reactive]

Rows of a tuning config differ only in their swept dotted parameters (row field `job`); each combination becomes one
entry. Reported per combination: paired delta p99 (mean, 95 % CI, n), delta peak, moves per session-day and refused
scale-ins, sorted by delta p99.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import frontier as F

SKIP = {"policy", "controller", "target", "spinup_s", "seed"}


def tag(row):
    j = row.get("job", {})
    return ",".join(f"{k.split('.')[-1]}={j[k]:g}" if isinstance(j[k], (int, float)) else f"{k.split('.')[-1]}={j[k]}"
                    for k in sorted(j) if k not in SKIP)


def rank(ref_rows, tune_rows, ref_ctrl="reactive"):
    rows = [dict(r, policy_key="ref") for r in ref_rows if "error" not in r and r["ctrl_key"] == ref_ctrl]
    combos = {}
    for r in tune_rows:
        if "error" in r:
            continue
        key = (r["ctrl_key"], tag(r))
        combos.setdefault(key, []).append(dict(r, policy_key=key[1] or "default"))
    out = []
    for (ctl, t), rs in combos.items():
        allr = rows + rs
        p = F.paired(allr, ("ref", ref_ctrl), (t or "default", ctl))
        pk = F.paired(allr, ("ref", ref_ctrl), (t or "default", ctl), metric="peak")
        mv = F.paired(allr, ("ref", ref_ctrl), (t or "default", ctl), metric="mig")
        at48 = [r for r in rs if r["target"] == 48.0]
        out.append(dict(ctrl=ctl, combo=t or "default", d=p["d"], lo=p["lo"], hi=p["hi"], n=p["n"], verdict=p["verdict"],
                        dpeak=pk["d"], moves=mv["val"],
                        refused=float(np.mean([r["n_refused"] for r in at48])) if at48 else np.nan))
    return sorted(out, key=lambda x: (x["ctrl"], np.inf if np.isnan(x["d"]) else x["d"]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("ref"); p.add_argument("tune", nargs="+"); p.add_argument("--ref-ctrl", default="reactive")
    a = p.parse_args(argv)
    ref = json.load(open(a.ref))
    tune = [r for f in a.tune for r in json.load(open(f))]
    print(f"{'ctrl':9s} {'combination':42s} {'dp99':>7s} {'95% CI':>17s}  n {'dpeak':>6s} {'moves':>6s} {'refused':>7s}  verdict")
    for x in rank(ref, tune, a.ref_ctrl):
        print(f"{x['ctrl']:9s} {x['combo']:42s} {x['d']:+7.2f} [{x['lo']:+6.2f}, {x['hi']:+6.2f}] {x['n']:2d} "
              f"{x['dpeak']:+6.2f} {x['moves']:6.2f} {x['refused']:7.1f}  {x['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
