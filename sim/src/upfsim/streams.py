"""Named random streams: every source of randomness in a run is a stream derived from (seed, name[, key...]).

A stream depends only on the seed, its name and its key, never on which other streams exist or how much they
were used. So adding a consumer, a policy that draws more, or a site leaves every other stream unchanged, and
the same traffic (arrivals, activity, bursts) is seen by every policy run with the same seed.

    stream(seed, "traffic.arrivals")            arrivals per bundle, heaviness type and lifetime branch
    stream(seed, "traffic.burst", site, slot)   burst noise of the sessions on one UPF slot

STREAMS lists every name the simulator uses.
"""
from __future__ import annotations

import zlib

import numpy as np

STREAMS = {
    "traffic.initial": "the initial population",
    "start.place": "the seeded start state: which UPFs of a site take the remainder of an even split",
    "traffic.arrivals": "arrivals per bundle, heaviness type and lifetime branch",
    "traffic.activity": "the activity noise per locality (slow and fast OU)",
    "traffic.burst": "burst noise per (site, slot): the ON/OFF fluctuation of the sessions on a UPF",
    "plant.survival": "which sessions end",
    "plant.heaviness": "heaviness re-draws (when enabled)",
    "placement": "chunk composition and order of arrivals; which SMF handles a chunk",
    "migration": "which sessions move (routine moves, fill-assist, evacuation)",
    "smf": "the SMF's random choices (P2C candidates, weighted random selection)",
    "planner": "the placement planner's own randomness",
    "controller": "the count controller's own randomness (MPC-J)",
    "reports.error": "load- and usage-report error (information.obs_err)",
}


def stream(seed: int, name: str, *key: int) -> np.random.Generator:
    if name not in STREAMS:
        raise KeyError(f"unknown random stream {name!r}")
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode())] + [int(k) for k in key]))
