"""Mixed fleet (site 1 UPFs at 2x capacity): energy at equal p99 as a function of the big-UPF power ratio r.

    python docs/analysis/paper2/mixed_fleet.py [suffix]      # default suffix _v4s10

Per seed: the reference (JSQ-R) p99 at target 48 is the service level; every policy's hours are interpolated (in
p99, along its target sweep) to that level. With inst_h (a 2x UPF counts 1) and cap_h (it counts 2), standard- and
big-UPF hours are H_std = 2 inst_h - cap_h and H_big = cap_h - inst_h, so the energy for power ratio r is
E(r) = H_std + r H_big = (2 - r) inst_h + (r - 1) cap_h. Reported: saving vs the reference, mean +- s.e. over seeds,
and the break-even r at which the saving vanishes.
"""
import json
import sys

import numpy as np

from upfsim.analysis.frontier import D
REF = "jsq-rate300"
POL = {"jsq-rate300": "JSQ-R", "jsq": "JSQ", "jsq-risk": "JSQ-RISK", "jsq-risk-rate300": "JSQ-RISK-R",
       "p2c-ewma300": "P2C-S", "jwq": "JWQ", "twotier": "TWO-TIER", "twotier-fit": "TWO-TIER/fit"}
RS = (1.0, 1.25, 1.5, 1.75, 2.0)


def hours_at(rows, pol, ctl, seed, p_ref):
    rr = sorted([r for r in rows if r["policy_key"] == pol and r["ctrl_key"] == ctl and r["seed"] == seed],
                key=lambda r: r["target"])
    p = np.array([r["p99"] for r in rr]); i = np.array([r["inst_h"] for r in rr]); c = np.array([r["cap_h"] for r in rr])
    o = np.argsort(p); p, i, c = p[o], i[o], c[o]
    if not (p[0] <= p_ref <= p[-1]):
        return None
    return float(np.interp(p_ref, p, i)), float(np.interp(p_ref, p, c))


def main(suf="_v4s10"):
    for ctl, f in (("mpc-dist", "mpcd"), ("reactive", "react")):
        rows = [r for r in json.load(open(f"{D}regime3B_capmix_cap_{f}{suf}.json")) if "error" not in r]
        seeds = sorted({r["seed"] for r in rows})
        print(f"\n### Mixed fleet, {ctl}: hours at the reference's p99 (JSQ-R, target 48); saving vs JSQ-R in %")
        print(f"  {'policy':12s} {'H_std':>6s} {'H_big':>6s} " + " ".join(f"{'r=' + format(r, 'g'):>12s}" for r in RS)
              + f"  {'break-even r':>13s}  n")
        for pol, name in POL.items():
            sav = {r: [] for r in RS}; be = []; hs = []; hb = []
            for s in seeds:
                ref = [r for r in rows if r["policy_key"] == REF and r["ctrl_key"] == ctl and r["seed"] == s
                       and r["target"] == 48.0]
                if not ref:
                    continue
                p_ref = ref[0]["p99"]
                a, b = hours_at(rows, REF, ctl, s, p_ref), hours_at(rows, pol, ctl, s, p_ref)
                if a is None or b is None:
                    continue
                (ir, cr), (ip, cp_) = a, b
                hs.append(2 * ip - cp_); hb.append(cp_ - ip)
                for r in RS:
                    er, ep = (2 - r) * ir + (r - 1) * cr, (2 - r) * ip + (r - 1) * cp_
                    sav[r].append(100 * (1 - ep / er))
                di, dc = ip - ir, cp_ - cr
                if abs(dc - di) > 1e-9:
                    be.append((dc - 2 * di) / (dc - di))
            if not hs:
                continue
            n = len(hs)
            cells = " ".join(f"{np.mean(sav[r]):+6.1f}±{np.std(sav[r], ddof=1) / np.sqrt(n):4.1f}" for r in RS)
            b_ = f"{np.median(be):6.2f}" if be else "     -"
            print(f"  {name:12s} {np.mean(hs):6.0f} {np.mean(hb):6.0f} {cells}  {b_:>13s}  {n}")


if __name__ == "__main__":
    main(*sys.argv[1:])
