"""Fill trace: why filling a new UPF with the heaviest sessions, to the same load, gives a worse
tail than a random draw, even with exact information.

Runs the fill 2x2 cells with fill by load (random vs heaviest first, d_u 0 and 300 s), plus fill by count / heaviest
first as the mechanical contrast, for one seed (JSQ, REACT, target 48), with the engine's per-UPF detail trace
(state, sessions, heaviest-type sessions, UpfOI split into session term, mean-throughput term and burst remainder,
once per epoch). Writes:

  * raw arrays per variant: runs/fill_trace/<key>.npz (not in the repo; ~4 MB each)
  * summary: docs/figures/data/v6_fill_trace.json
      - "event": every UPF that enters service after a scale-out, followed for 12 h; per lag, the mean over events
        of its sessions, heavy share and each load component minus the site's serving mean at that epoch
      - "tail": the epochs where the worst UPF is in its own top 1 %; share of them whose worst UPF entered service
        within 1/3/6/12 h, and that UPF's mean excess over its site's mean per component

    python docs/analysis/configs/paper2/v6/extra/fill_trace.py [--seed 1] [--workers 5]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
from upfsim import runner  # noqa: E402
from upfsim.constants import DRAIN, EVAC, SERVE  # noqa: E402

CFG = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6" / "tier5" / "fill_2x2_v6s10.yaml"
OUT = ROOT / "docs" / "figures" / "data" / "v6_fill_trace.json"
RAW = Path(os.path.expanduser("runs/fill_trace"))
VARIANTS = {   # key: (fill_rule, fill_pick, d_u)
    "load_random_d0": ("load", "random", 0), "load_heavy_d0": ("load", "heavy", 0),
    "load_random_d300": ("load", "random", 300), "load_heavy_d300": ("load", "heavy", 300),
    "count_heavy_d300": ("count", "heavy", 300),
}
LAGS_H = 12.0
COMP = ("l_sess", "l_mean", "l_burst")


def run(args):
    key, seed = args
    rule, pick, du = VARIANTS[key]
    _, jobs, _ = runner.prepare(str(CFG), overrides={"sweep.policy": ["jsq"], "sweep.controller": ["reactive"],
                                                     "sweep.target": [48]}, seeds=[seed])
    jobs = [j for j in jobs if (j["job"]["lifecycle.fill_rule"], j["job"]["lifecycle.fill_pick"],
                                j["job"]["information.usage_report_delay_s"]) == (rule, pick, du)]
    assert len(jobs) == 1, (key, len(jobs))
    det = []
    k = runner.run_job(jobs[0], trace_detail=det)
    if "error" in k:
        raise RuntimeError(f"{key}: {k['error']}\n{k['tb']}")
    arr = {f: np.array([d[f] for d in det]) for f in ("t", "st", "n", "n_heavy") + COMP}
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / f"{key}.npz", **arr)
    return key, {kk: k[kk] for kk in ("p99", "peak", "inst_h", "mig_per_sess_day", "n_scale_out")}, arr


def summarize(arr, site):
    st, n, nh = arr["st"], arr["n"].astype(float), arr["n_heavy"].astype(float)
    E, M = st.shape
    serve = st == SERVE
    on = serve | (st == DRAIN) | (st == EVAC)
    load = sum(arr[c] for c in COMP)
    nS = int(site.max()) + 1
    # site serving means per epoch, per component
    def site_mean(x):
        out = np.zeros_like(x)
        for s_ in range(nS):
            m = (site == s_)
            cnt = (serve[:, m]).sum(1)
            mean = np.where(cnt > 0, (x[:, m] * serve[:, m]).sum(1) / np.maximum(cnt, 1), np.nan)
            out[:, m] = mean[:, None]
        return out
    ex = {c: arr[c] - site_mean(arr[c]) for c in COMP}
    ex["n"] = n - site_mean(n)
    hshare = np.where(n > 0, nh / np.maximum(n, 1), np.nan)
    ex["heavy_share"] = hshare - site_mean(np.nan_to_num(hshare))
    # entry epochs: a UPF that is serving now and was not serving one epoch earlier
    entry = np.zeros((E, M), bool); entry[1:] = serve[1:] & ~serve[:-1]
    L = int(LAGS_H * 60)
    prof = {f: np.zeros(L) for f in ("n",) + COMP + ("heavy_share",)}; cnt = np.zeros(L)
    since = np.full((E, M), np.inf)                     # hours since the UPF last entered service
    last = np.full(M, -np.inf)
    for e in range(E):
        last[entry[e]] = arr["t"][e]
        since[e] = (arr["t"][e] - last) / 3600.0
    n_events = 0
    for e, j in zip(*np.where(entry)):
        n_events += 1
        for lag in range(min(L, E - e)):
            if not serve[e + lag, j]:
                break
            cnt[lag] += 1
            for f in prof:
                v = ex[f][e + lag, j]
                if np.isfinite(v):
                    prof[f][lag] += v
    prof = {f: (v / np.maximum(cnt, 1)).round(3).tolist() for f, v in prof.items()}
    # tail attribution
    lw = np.where(on, load, -np.inf)
    jw = lw.argmax(1); worst = lw.max(1)
    top = worst >= np.percentile(worst, 99)
    idx = np.where(top)[0]
    tail = dict(n_epochs=int(top.sum()), worst_p99=float(np.percentile(worst, 99)),
                share_entered_within_h={str(h): float(np.mean(since[idx, jw[idx]] <= h)) for h in (1, 3, 6, 12)},
                excess={f: float(np.nanmean(ex[f][idx, jw[idx]])) for f in ("n",) + COMP + ("heavy_share",)},
                level={f: float(np.mean(arr[f][idx, jw[idx]])) for f in COMP})
    return dict(n_events=n_events, events_at_lag=cnt.astype(int).tolist()[::30], lag_epochs=list(range(L)),
                profile=prof, tail=tail)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    _, jobs, _ = runner.prepare(str(CFG), seeds=[a.seed])
    from upfsim.runner import make_world
    site = np.asarray(make_world(jobs[0]).upf_site)
    out = dict(seed=a.seed, config=str(CFG.relative_to(ROOT)), lags_h=LAGS_H, variants={})
    with ProcessPoolExecutor(a.workers) as ex:
        for key, kp, arr in ex.map(run, [(k, a.seed) for k in VARIANTS]):
            print(f"=== {key}: p99 {kp['p99']:.1f}  inst_h {kp['inst_h']:.0f}", flush=True)
            out["variants"][key] = dict(kpis=kp, **summarize(arr, site))
    OUT.write_text(json.dumps(out))
    for key, v in out["variants"].items():
        t = v["tail"]
        print(f"{key:18s} p99 {v['kpis']['p99']:6.1f}  events {v['n_events']:3d}  tail: entered<=3h "
              f"{t['share_entered_within_h']['3']:.2f}  excess sess {t['excess']['l_sess']:+.1f} mean "
              f"{t['excess']['l_mean']:+.1f} burst {t['excess']['l_burst']:+.1f}  heavy-share {t['excess']['heavy_share']:+.3f}"
              f"  n {t['excess']['n']:+.0f}", flush=True)
    print("=== wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
