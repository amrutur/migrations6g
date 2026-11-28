"""Reference cells re-run on the workstation, so confirmation runs (extra/confirm.py) are paired with references
from the same machine. Runs are deterministic per machine but not bit-identical across machines (numerical
libraries differ; one flipped integer decision makes a trajectory diverge), so cluster rows are not exact
references for workstation runs.

    python docs/analysis/configs/paper2/v6/extra/local_refs.py [--workers 20]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "sim" / "src"))
from upfsim import runner  # noqa: E402

V6 = ROOT / "docs" / "analysis" / "configs" / "paper2" / "v6"
OUT = ROOT / "docs" / "figures" / "data" / "v6_ref_{name}.json"
REFS = {"count_react": ("tier1/count_v6s10.yaml", ("jsq", "reactive")),
        "capped_jsqr": ("tier2/capped_place_v6s10.yaml", ("jsq-rate300", "mpc-dist"))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args(argv)
    prepared = []
    for name, (cfgp, (pol, ctl)) in REFS.items():
        cfg, jobs, _ = runner.prepare(str(V6 / cfgp), overrides={"name": f"ref_{name}", "sweep.policy": [pol],
                                                                 "sweep.controller": [ctl], "sweep.target": [48]})
        prepared.append((cfg, jobs, str(OUT).format(name=name)))
    runner.run_batch(prepared, workers=a.workers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
