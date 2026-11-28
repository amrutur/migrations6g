"""Command line: `python -m upfsim <command>` (or `upfsim <command>` when installed).

  run CONFIG.yaml [--workers N] [--seeds 1 2] [--set path=value ...] [--out PATH] [--dry-run]
  batch CONFIG.yaml ... | --list FILE  [--index N] [--workers N]   one worker pool for several configs
  show CONFIG.yaml [--set ...]                                     resolved config and job count
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from . import config as C
from . import runner


def _common(p):
    p.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                   help="override a parameter, e.g. --set information.obs_err=0.05 (value parsed as YAML)")
    p.add_argument("--seeds", type=int, nargs="+", help="override seeds")


def _configs_from(a):
    paths = list(a.configs or [])
    if a.list:
        lines = [l.strip() for l in open(a.list) if l.strip() and not l.strip().startswith("#")]
        if a.index:
            lines = [lines[a.index - 1]]
        paths += lines
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(prog="upfsim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one config"); r.add_argument("config"); _common(r)
    r.add_argument("--workers", type=int, default=8); r.add_argument("--out")
    r.add_argument("--dry-run", action="store_true", help="resolve and count jobs, do not run")
    b = sub.add_parser("batch", help="run several configs in one worker pool")
    b.add_argument("configs", nargs="*"); b.add_argument("--list", help="file with one config path per line")
    b.add_argument("--index", type=int, help="with --list: run only the N-th config (1-based; PBS array index)")
    b.add_argument("--workers", type=int, default=8); _common(b)
    s = sub.add_parser("show", help="print the resolved config"); s.add_argument("config"); _common(s)
    tr = sub.add_parser("trace", help="write the traffic of a config and seed to a trace file (.npz)")
    tr.add_argument("config"); tr.add_argument("--seed", type=int, default=1); tr.add_argument("--out", required=True)
    tr.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    ir = sub.add_parser("import-sessions", help="write a traffic trace (.npz) from per-session records (CSV)")
    ir.add_argument("config"); ir.add_argument("records"); ir.add_argument("--seed", type=int, default=1)
    ir.add_argument("--out", required=True)
    g = sub.add_parser("import-graphml", help="write a topology file from a GraphML network (e.g. Topology Zoo)")
    g.add_argument("graphml"); g.add_argument("--out", required=True, help="topology YAML to write")
    g.add_argument("--slots", type=int, default=16, help="UPF slots per site")
    g.add_argument("--ms-per-km", type=float, default=0.005, help="link latency per km of great-circle distance")
    sub.add_parser("interfaces", help="list modelled interfaces: STANDARD vs DRAFT-STANDARD-PROPOSAL")
    a = p.parse_args(argv)

    if a.cmd == "interfaces":
        from . import interfaces
        print(interfaces.markdown())
        return 0

    if a.cmd == "trace":
        from .traffic_source import SyntheticSource, meta_of, save_trace
        cfg, jobs, _ = runner.prepare(a.config, C.parse_set(a.set), seeds=[a.seed])
        job = jobs[0]; t = job["time"]
        steps = int(round((t["warmup_h"] + t["measure_h"]) * 3600.0 / t["dt_s"]))
        w = runner.make_world(job)
        save_trace(SyntheticSource(w.traffic, a.seed), a.out, steps, dict(meta_of(job), seed=a.seed))
        print(f"{a.out}: {steps} steps of {w.traffic.V} bundles")
        return 0

    if a.cmd == "import-sessions":
        from .traffic_source import from_session_records, meta_of, save_trace
        cfg, jobs, _ = runner.prepare(a.config, seeds=[a.seed])
        job = jobs[0]; t = job["time"]
        steps = int(round((t["warmup_h"] + t["measure_h"]) * 3600.0 / t["dt_s"]))
        w = runner.make_world(job)
        save_trace(from_session_records(a.records, w.traffic, a.seed, steps), a.out, steps,
                   dict(meta_of(job), seed=a.seed, records=os.path.basename(a.records)))
        print(f"{a.out}: {steps} steps from {a.records}")
        return 0

    if a.cmd == "import-graphml":
        from . import topology
        t = topology.from_graphml(a.graphml, slots=a.slots, ms_per_km=a.ms_per_km)
        with open(a.out, "w") as fh:
            fh.write(f"# imported from {os.path.basename(a.graphml)} by `upfsim import-graphml`: one site per node, serving "
                     "locality l<i>;\n# link latency from its latency_ms attribute, else great-circle distance.\n")
            yaml.safe_dump(t, fh, sort_keys=False, default_flow_style=None, width=120)
        print(f"{a.out}: {len(t['sites'])} sites, {len(t['links'])} links")
        return 0

    ov = runner.C.parse_set(a.set)
    if a.cmd == "show":
        cfg, jobs, out = runner.prepare(a.config, ov, seeds=a.seeds)
        print(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=False,
                             default_flow_style=None))
        print(f"# {len(jobs)} jobs -> {out}; digest {cfg['_digest']}; explicit: {', '.join(cfg['_explicit'])}")
        return 0
    if a.cmd == "run":
        prep = [runner.prepare(a.config, ov, out=a.out, seeds=a.seeds)]
        if a.dry_run:
            print(f"{len(prep[0][1])} jobs -> {prep[0][2]}")
            return 0
    else:
        prep = [runner.prepare(c, ov, seeds=a.seeds) for c in _configs_from(a)]
    res = runner.run_batch(prep, workers=a.workers, log=lambda m: print(m, flush=True))
    errs = sum("error" in r for rows in res.values() for r in rows)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
