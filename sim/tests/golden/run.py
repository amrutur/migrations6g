"""Write or check the golden set.

    python tests/golden/run.py --write [--workers 16]     # regenerate golden.json (a deliberate change of results)
    python tests/golden/run.py --check [--workers 16]     # compare the current code against golden.json
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as G  # noqa: E402


def timed(name):
    t = time.time(); row = G.run(name)
    return name, row, time.time() - t


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += [f"{path}{k}: missing on one side"] if (k not in a or k not in b) else diff(a[k], b[k], f"{path}{k}.")
        return out
    return [] if a == b else [f"{path[:-1]}: {a!r} != {b!r}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = a.only or list(G.CASES)
    with ProcessPoolExecutor(min(a.workers, len(names))) as ex:
        res = list(ex.map(timed, names))
    rows = {n: r for n, r, _ in res}
    print("seconds per case:", {n: round(s) for n, _, s in res}, " total", round(sum(s for *_, s in res)))
    if a.write:
        old = json.load(open(G.GOLDEN)) if (a.only and G.GOLDEN.exists()) else {}
        json.dump({**old, **rows}, open(G.GOLDEN, "w"), indent=1, sort_keys=True)
        print("wrote", G.GOLDEN, len(rows), "cases")
    if a.check:
        gold = json.load(open(G.GOLDEN)); bad = 0
        for n in names:
            d = diff(gold[n], rows[n])
            bad += bool(d)
            print(f"{n:28s}", "identical" if not d else f"{len(d)} differences, e.g. {d[:3]}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
