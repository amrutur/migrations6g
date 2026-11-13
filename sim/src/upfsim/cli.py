"""Command line: `python -m upfsim <command>` (or `upfsim <command>` when installed).

  run CONFIG.yaml [--workers N] [--seeds 1 2] [--set path=value ...] [--out PATH] [--dry-run]
  batch CONFIG.yaml ... | --list FILE  [--index N] [--workers N]   one worker pool for several configs
  show CONFIG.yaml [--set ...]                                     resolved config and job count
  from-spec SPEC [--dir DIR]                                       convert v4 spec lines to YAML configs
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from . import legacy, runner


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
    f = sub.add_parser("from-spec", help="convert v4 spec lines to YAML configs")
    f.add_argument("spec"); f.add_argument("--dir", required=True)
    sub.add_parser("interfaces", help="list modelled interfaces: STANDARD vs DRAFT-STANDARD-PROPOSAL")
    a = p.parse_args(argv)

    if a.cmd == "interfaces":
        from . import interfaces
        print(interfaces.markdown())
        return 0

    if a.cmd == "from-spec":
        os.makedirs(a.dir, exist_ok=True)
        for line in legacy.spec_lines(a.spec):
            cfg, out, _ = legacy.to_config(line)
            dest = os.path.join(a.dir, cfg["name"] + ".yaml")
            with open(dest, "w") as fh:
                fh.write(f"# converted from {a.spec}: {line}\n")
                yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=None)
            print(dest)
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
