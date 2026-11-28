"""Speed benchmark: three golden cases, run one after the other on one core (no parallel load).

    python tests/golden/bench.py            # print the times and compare with bench.json
    python tests/golden/bench.py --write    # store them as the reference

A refactoring stage should stay within 10 % of the reference on the same machine.
"""
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as G  # noqa: E402

NAMES = ["jsq_react", "twotier_react", "greedyz_capped"]
REF = Path(__file__).resolve().parent / "bench.json"


def main():
    t = {}
    for n in NAMES:
        best = float("inf")
        for _ in range(2):                                  # best of two
            t0 = time.perf_counter(); G.run(n); best = min(best, time.perf_counter() - t0)
        t[n] = round(best, 2)
    ref = json.load(open(REF)) if REF.exists() else None
    for n in NAMES:
        r = ref["seconds"].get(n) if ref else None
        print(f"{n:16s} {t[n]:7.2f} s" + (f"   reference {r:7.2f} s   ratio {t[n] / r:.2f}" if r else ""))
    if "--write" in sys.argv:
        json.dump({"machine": platform.node(), "processor": platform.processor(), "seconds": t}, open(REF, "w"), indent=1)
        print("wrote", REF)


if __name__ == "__main__":
    main()
