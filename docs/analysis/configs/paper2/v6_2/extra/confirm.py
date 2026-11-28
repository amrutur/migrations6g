"""Confirmation runs for the capped-site cells of v6.2, run on the cluster.

For each cell and seed, invert the compared policy's target -> instance-hours curve at the reference's own
instance-hours at target 48 in that seed (JSQ-R with MPC-D, from the same v6.2 sweep), run the policy once at that
target, and save the rows. Every direct comparison is then at equal instance-hours, paired over seeds, on one
machine and one code revision.

    python docs/analysis/configs/paper2/v6_2/extra/confirm.py [--workers 60] [--dry] [--only cell1,cell2]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
from upfsim import runner  # noqa: E402

import os  # noqa: E402

CL = Path(os.environ.get("V62_OUT", ROOT / "cluster" / "outputs" / "paper2" / "v6_2"))   # V62_OUT: a smoke test's folder
CFG = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6_2" / "tier2"
REF = ("capped_jsqr_v62s10", ("jsq-rate300", "mpc-dist"))
# cell: (config and rows of the compared policy, its (policy, controller))
CELLS = {
    "slot": ("capped_slot_v62s10", ("slot_jsq-rate300", "mpc-dist")),
    "slot_so": ("capped_slot_so_v62s10", ("slot_jsq-rate300", "mpc-dist")),
    "gm1": ("capped_gm1_v62s10", ("greedyr@1e-3", "mpc-dist")),
    "slot_gm1": ("capped_slot_gm1_v62s10", ("slot_greedyr@1e-3", "mpc-dist")),
    "tt3": ("capped_tt3_v62s10", ("twotier@3e-3", "mpc-dist")),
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
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) - {""}
    rr = rows(REF[0]); prepared = []
    for name, (ef, e) in CELLS.items():
        if only and name not in only:
            continue
        er = rows(ef)
        tg = {s: matched_target(er, e, rr, REF[1], s) for s in range(1, 11)}
        print(name, tg, flush=True)
        seeds = [s for s, t in tg.items() if t is not None]
        if not seeds:
            continue
        cfg, jobs, _ = runner.prepare(str(CFG / f"{ef}.yaml"), overrides={"name": f"confirm_{name}_v62s10", "sweep.target": [48],
                                                                        "output": str(CL / f"confirm_{name}_v62s10.json")},
                                      seeds=seeds)
        for j in jobs:
            j["job"]["target"] = tg[j["job"]["seed"]]          # the seed's matched target (run_job reads it here)
        prepared.append((cfg, jobs, str(CL / f"confirm_{name}_v62s10.json")))
    print(sum(len(p[1]) for p in prepared), "jobs", flush=True)
    if not a.dry:
        runner.run_batch(prepared, workers=a.workers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
