"""Confirmation runs for the headline equal-instance-hours cells of the v6 sweep.

For each cell and seed, invert the compared policy's target -> instance-hours curve (v6 cluster rows) at the
reference's own instance-hours at target 48 in that seed, run the policy once at that target, and save the rows.
`python -m upfsim.analysis.v6` then reports the directly measured difference next to the interpolated one, and the
capped-site planners head to head at the same (matched) instance-hours.

    python docs/analysis/configs/paper2/v6/extra/confirm.py [--workers 30] [--dry] [--only cell1,cell2]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
from upfsim import runner  # noqa: E402

CL = ROOT / "cluster" / "outputs" / "paper2" / "v6"
V6 = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6"
OUT = ROOT / "docs" / "figures" / "data" / "v6_confirm_{name}.json"

REACT = ("count_v6s10", ("jsq", "reactive"))
JSQR_CAP = ("capped_place_v6s10", ("jsq-rate300", "mpc-dist"))     # strongest non-migrating rule at the capped site
# name: (config of the compared policy, its rows, (policy, controller), (reference rows, reference (policy, controller)))
CELLS = {
    "count_mpce": ("tier1/count_v6s10.yaml", "count_v6s10", ("jsq", "mpc-even"), REACT),
    "count_mpcd": ("tier1/count_v6s10.yaml", "count_v6s10", ("jsq", "mpc-dist"), REACT),
    "count_hpa": ("tier1/count_v6s10.yaml", "count_v6s10", ("jsq", "hpa"), REACT),
    "count_slow15": ("tier1/req_cooldown_v6s10.yaml", "req_cooldown_v6s10", ("jsq", "reactive-slow@15"), REACT),
    "joint_mpcj": ("tier3/joint_v6s10.yaml", "joint_v6s10", ("jsq-ewma300", "joint-mpc"), REACT),
    "capped_gm1": ("tier2/capped_mig_md_v6s10.yaml", "capped_mig_md_v6s10", ("greedyr@1e-3", "mpc-dist"), JSQR_CAP),
    "capped_gm3": ("tier2/capped_mig_md_v6s10.yaml", "capped_mig_md_v6s10", ("greedyr@3e-3", "mpc-dist"), JSQR_CAP),
    "capped_tt1": ("tier2/capped_mig_md_v6s10.yaml", "capped_mig_md_v6s10", ("twotier@1e-3", "mpc-dist"), JSQR_CAP),
    "capped_tt3":("tier2/capped_mig_md_v6s10.yaml", "capped_mig_md_v6s10", ("twotier@3e-3", "mpc-dist"), JSQR_CAP),
    "capped_ttm": ("tier2/capped_mig_md_v6s10.yaml", "capped_mig_md_v6s10", ("twotier@1e-2", "mpc-dist"), JSQR_CAP),
}


def rows(name):
    return [r for r in json.load(open(CL / f"{name}.json")) if "error" not in r]


def matched_target(er, e, rr, ref, seed):
    """Target at which entry e's instance-hours equal the reference's at target 48 in this seed (None: no overlap)."""
    x = [r for r in rr if (r["policy_key"], r["ctrl_key"]) == ref and r["seed"] == seed and r["target"] == 48.0]
    c = sorted([(r["inst_h"], r["target"]) for r in er if (r["policy_key"], r["ctrl_key"]) == e and r["seed"] == seed])
    if not x or len(c) < 2:
        return None
    h, t = np.array([a for a, _ in c]), np.array([b for _, b in c])
    if not (h[0] <= x[0]["inst_h"] <= h[-1]):
        return None
    return round(float(np.interp(x[0]["inst_h"], h, t)), 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) - {""}
    prepared = []
    for name, (cfgp, ef, e, (rf, ref)) in CELLS.items():
        if only and name not in only:
            continue
        er, rr = rows(ef), rows(rf)
        tg = {s: matched_target(er, e, rr, ref, s) for s in range(1, 11)}
        print(name, tg, flush=True)
        seeds = [s for s, t in tg.items() if t is not None]
        cfg, jobs, _ = runner.prepare(str(V6 / cfgp), overrides={"name": f"confirm_{name}", "sweep.policy": [e[0]],
                                                                 "sweep.controller": [e[1]], "sweep.target": [48]},
                                      seeds=seeds)
        for j in jobs:
            j["job"]["target"] = tg[j["job"]["seed"]]          # the seed's matched target (run_job reads it here)
        prepared.append((cfg, jobs, str(OUT).format(name=name)))
    print(sum(len(p[1]) for p in prepared), "jobs", flush=True)
    if not a.dry:
        runner.run_batch(prepared, workers=a.workers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
