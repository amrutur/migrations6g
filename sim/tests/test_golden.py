"""Golden set: the result rows of 18 short runs must equal tests/golden/golden.json exactly (see golden/cases.py)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))
import cases as G  # noqa: E402
from run import diff  # noqa: E402

GOLD = json.load(open(G.GOLDEN)) if G.GOLDEN.exists() else {}


@pytest.mark.parametrize("name", list(G.CASES))
def test_golden(name):
    assert name in GOLD, "no stored row: run python tests/golden/run.py --write"
    d = diff(GOLD[name], G.run(name))
    assert not d, d[:5]
