"""The interface registry and the [IF:<id>] markers in the code agree (upfsim.interfaces)."""
import re
from pathlib import Path

from upfsim import interfaces as I

SRC = Path(I.__file__).parent


def _markers():
    found = {}
    for f in SRC.glob("*.py"):
        if f.name == "interfaces.py":
            continue
        for m in re.finditer(r"\[IF:([A-Za-z0-9]+)\]", f.read_text()):
            found.setdefault(m.group(1), set()).add(f.name)
    return found


def test_every_marker_is_registered_and_every_entry_is_marked():
    found = _markers()
    assert set(found) <= set(I.REGISTRY), set(found) - set(I.REGISTRY)
    assert set(I.REGISTRY) <= set(found), set(I.REGISTRY) - set(found)


def test_statuses_and_proposals_are_well_formed():
    for i in I.REGISTRY.values():
        assert i.status in (I.STANDARD, I.PARTIAL, I.PROPOSAL)
        if i.status == I.STANDARD:
            assert i.clauses, i.id
        else:
            assert i.gap and i.proposal, i.id
    assert "DRAFT-STANDARD-PROPOSAL" in I.markdown()
