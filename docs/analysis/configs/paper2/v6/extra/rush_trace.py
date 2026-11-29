"""Rush time series for the paper's figure: worst-UPF UpfOI and serving UPFs through the measured window, seed 1,
JSQ placement, target 48, for the lifecycle variants that matter (the configs of the v6 sweep, one job each).

    python docs/analysis/configs/paper2/v6/extra/rush_trace.py [--workers 4] [--seed 1]

Writes docs/figures/data/v6_rush_trace.json: {variant: {"t_h": [...], "worst": [...], "upfs": [...], "kpis": {...}}},
downsampled to one point per 60 s epoch (the worst-UPF value is the maximum over the epoch's steps).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
from upfsim import runner  # noqa: E402

V6 = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6"
OUT = ROOT / "docs" / "figures" / "data" / "v6_rush_trace.json"
VARIANTS = {   # label: (config, controller)
    "REACT, full-migration lifecycle": ("tier1/count_v6s10.yaml", "reactive"),
    "REACT, no fill-assist": ("tier1/lifecycle_nofill_v6s10.yaml", "reactive"),
    "REACT, standards-only": ("tier1/standards_v6s10.yaml", "reactive"),
    "MPC-E, full-migration lifecycle": ("tier1/count_v6s10.yaml", "mpc-even"),
}


def one(args):
    label, cfgp, ctl, seed = args
    _, jobs, _ = runner.prepare(str(V6 / cfgp), overrides={"sweep.policy": ["jsq"], "sweep.controller": [ctl],
                                                           "sweep.target": [48]}, seeds=[seed])
    assert len(jobs) == 1, (label, len(jobs))
    tr = []
    k = runner.run_job(jobs[0], trace=tr)
    if "error" in k:
        raise RuntimeError(f"{label}: {k['error']}\n{k['tb']}")
    t = np.array([x[0] for x in tr]); wv = np.array([x[1] for x in tr]); u = np.array([x[2].sum() for x in tr])
    ep = np.floor((t - t[0]) / 60.0).astype(int)
    n = ep.max() + 1
    worst = np.full(n, -np.inf); np.maximum.at(worst, ep, wv)
    upfs = np.zeros(n); np.add.at(upfs, ep, u); upfs /= np.bincount(ep, minlength=n)
    t_h = (t[0] + 60.0 * np.arange(n)) / 3600.0
    return label, dict(t_h=np.round(t_h, 4).tolist(), worst=np.round(worst, 2).tolist(), upfs=np.round(upfs, 2).tolist(),
                       kpis={q: k[q] for q in ("p99", "peak", "inst_h", "n_scale_out", "qos_viol")}, seed=seed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default="", help="variant labels separated by ;")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(a.workers) as ex:
        only = set(a.only.split(";")) - {""}
        res = dict(ex.map(one, [(lab, c, ctl, a.seed) for lab, (c, ctl) in VARIANTS.items() if not only or lab in only]))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"))
    for lab, r in res.items():
        print(lab, {q: round(float(v), 3) for q, v in r["kpis"].items()})
    print("wrote", out)


if __name__ == "__main__":
    main()
