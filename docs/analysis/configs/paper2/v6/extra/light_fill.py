"""Lightest-first fill: does preferring light donor sessions cost overload or moves, compared
with a random draw? Heavy sessions lose more bytes in a move (or release a larger burst on the new UPF if
buffered), so avoiding them limits per-user disruption; this checks what it does to overload and churn.

Ten seeds, JSQ, REACT, target 48 (same target; fill variants hardly move instance-hours), all on this machine:
fill by load with random / light / heavy picks at d_u 0 and 300 s, and fill by count with light picks (the
mirror of count/heavy, expected to under-fill). Seed 1 also records the per-UPF detail trace, summarized as in
fill_trace.py.

    python docs/analysis/configs/paper2/v6/extra/light_fill.py [--workers 30]

Writes docs/figures/data/v6_fill_light.json: {"rows": [kpis + variant], "trace": {variant: summary (seed 1)}}.
"""
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from upfsim import runner  # noqa: E402
import fill_trace as FT  # noqa: E402

CFG = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6" / "tier5" / "fill_2x2_v6s10.yaml"
OUT = ROOT / "docs" / "figures" / "data" / "v6_fill_light.json"
VARIANTS = {   # key: (fill_rule, fill_pick, d_u)
    "load_random_d0": ("load", "random", 0), "load_light_d0": ("load", "light", 0),
    "load_random_d300": ("load", "random", 300), "load_light_d300": ("load", "light", 300),
    "load_heavy_d300": ("load", "heavy", 300), "count_light_d300": ("count", "light", 300),
}
KP = ("p99", "peak", "inst_h", "mig_per_sess_day", "n_scale_out", "exposure", "qos_viol")


def jobs_for(seeds):
    _, jobs, _ = runner.prepare(str(CFG), overrides={"sweep.policy": ["jsq"], "sweep.controller": ["reactive"],
                                                     "sweep.target": [48]}, seeds=seeds)
    base = [j for j in jobs if (j["job"]["lifecycle.fill_rule"], j["job"]["lifecycle.fill_pick"]) == ("load", "random")]
    out = []
    for key, (rule, pick, du) in VARIANTS.items():
        for j in base:
            if j["job"]["information.usage_report_delay_s"] != du:
                continue
            j2 = copy.deepcopy(j)
            j2["lifecycle"]["fill_rule"] = rule; j2["lifecycle"]["fill_pick"] = pick
            j2["job"]["lifecycle.fill_rule"] = rule; j2["job"]["lifecycle.fill_pick"] = pick
            out.append((key, j2))
    return out


def run(arg):
    key, job = arg
    det = [] if job["job"]["seed"] == 1 else None
    k = runner.run_job(job, trace_detail=det)
    if "error" in k:
        return key, k, None
    row = dict({kk: k[kk] for kk in KP}, variant=key, seed=job["job"]["seed"],      # + provenance
               git=k.get("git"), upfsim=k.get("upfsim"), config=k.get("config"), job=job["job"])
    summ = None
    if det:
        arr = {f: np.array([d[f] for d in det]) for f in ("t", "st", "n", "n_heavy") + FT.COMP}
        summ = FT.summarize(arr, np.asarray(runner.make_world(job).upf_site))
    return key, row, summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args(argv)
    todo = jobs_for(list(range(1, 11)))
    print(len(todo), "jobs", flush=True)
    rows, trace, errs = [], {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, t) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            key, row, summ = f.result()
            if "error" in row:
                errs.append((key, row["error"])); print("ERROR", key, row["error"], flush=True); continue
            rows.append(row)
            if summ is not None:
                trace[key] = summ
            print(f"[{i}/{len(todo)}] {key} s{row['seed']} p99 {row['p99']:.1f} inst_h {row['inst_h']:.0f}", flush=True)
    OUT.write_text(json.dumps(dict(rows=rows, trace=trace, errors=errs)))
    # paired summary against the random draw at the same d_u
    by = {(r["variant"], r["seed"]): r for r in rows}
    mv = lambda r: sum(r["mig_per_sess_day"].values())
    print("\n| variant | p99 | Δp99 vs random (same d_u) | Δinst-h % | moves/sess-day | Δmoves | scale-outs | n |")
    for key, (rule, pick, du) in VARIANTS.items():
        ref = f"load_random_d{du}"
        ss = [s for s in range(1, 11) if (key, s) in by and (ref, s) in by]
        if not ss:
            continue
        def ci(x):
            x = np.array(x); h = 2.262 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            return f"{x.mean():+.2f} ± {h:.2f}"
        d = [by[(key, s)]["p99"] - by[(ref, s)]["p99"] for s in ss]
        dh = [100 * (by[(key, s)]["inst_h"] / by[(ref, s)]["inst_h"] - 1) for s in ss]
        dm = [mv(by[(key, s)]) - mv(by[(ref, s)]) for s in ss]
        print(f"| {key} | {np.mean([by[(key, s)]['p99'] for s in ss]):.1f} | {ci(d)} | {ci(dh)} | "
              f"{np.mean([mv(by[(key, s)]) for s in ss]):.2f} | {ci(dm)} | "
              f"{np.mean([by[(key, s)]['n_scale_out'] for s in ss]):.0f} | {len(ss)} |", flush=True)
    for key, t in trace.items():
        print(f"trace s1 {key}: tail entered<=3h {t['tail']['share_entered_within_h']['3']:.2f}, excess sess "
              f"{t['tail']['excess']['l_sess']:+.1f} mean {t['tail']['excess']['l_mean']:+.1f}, n {t['tail']['excess']['n']:+.0f}",
              flush=True)
    print("=== wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
