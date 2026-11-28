"""Traffic sources: the realised traffic of a run, step by step, independent of every decision.

A source yields, for simulator step k (in order, once each):

    initial()        (V, KH, B) int     sessions present at t = 0, per bundle, heaviness type, lifetime branch
    activity0()      (V,) float         per-session activity at t = 0, per bundle (daily profile; mean 1)
    activity(k)      (V,) float         per-session activity during step k (daily profile x noise)
    arrivals(k)      (V, KH, B) int     arrivals in step k still present at its end

`SyntheticSource` draws them from the traffic model (docs/workload_model.md) with the named streams
traffic.initial / .arrivals / .activity. `TraceSource` reads them from a file written by `save_trace`, so a run
can be driven by a recorded or hand-made trace. A trace holds what is common to every policy; the burst noise is
not stored (it would be C x M values per step) but drawn from the streams traffic.burst[site, slot] of the run's
seed (upfsim.plant.BurstNoise).

Trace file (.npz): format, the traffic and time sections it was made from (JSON), seed, dt, steps, and the arrays
initial (V, KH, B) int32, activity0 (V,), activity (steps, V), arrivals (steps, V, KH, B) int32.
"""
from __future__ import annotations

import json

import numpy as np

from .demand import DemandPlant
from .streams import stream

FORMAT = "upfsim-trace-1"


class SyntheticSource:
    def __init__(self, traffic, seed):
        self.dp = DemandPlant(traffic.demand, rngs={k: stream(seed, f"traffic.{k}") for k in ("initial", "arrivals", "activity")})
        self.dt = traffic.demand.dt
        self.survive = self.dp.survive_prob()                  # (B,) per step, by lifetime branch

    def initial(self):
        return self.dp.n

    def activity0(self):
        return self.dp.unit_rate(0.0) / self.dp.r_bar

    def activity(self, k):
        return self.dp.unit_rate(k * self.dt, self.dp._noise_mult()) / self.dp.r_bar

    def arrivals(self, k):
        return self.dp.arrival_draw(k * self.dt)


class TraceSource:
    def __init__(self, path, traffic=None, steps=None, meta_check=None):
        z = np.load(path, allow_pickle=False)
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        self.meta = json.loads(str(z["meta"]))
        if meta_check is not None and meta_check != {k: self.meta[k] for k in meta_check}:
            raise ValueError(f"{path}: made for a different traffic or time section than this run's")
        self._init, self._a0 = z["initial"].astype(np.int64), z["activity0"]
        self._act, self._arr = z["activity"], z["arrivals"]
        if steps is not None and len(self._arr) < steps:
            raise ValueError(f"{path}: {len(self._arr)} steps, the run needs {steps}")
        if traffic is not None:
            shape = (traffic.V, len(traffic.demand.heaviness.p), len(traffic.demand.dwell.q))
            if self._init.shape != shape:
                raise ValueError(f"{path}: arrays of shape {self._init.shape}, the traffic has {shape}")
        self.dt = float(self.meta["dt"])
        self.survive = np.exp(-self.dt / np.asarray(self.meta["lifetime_means_s"], float))

    def initial(self):
        return self._init.copy()

    def activity0(self):
        return self._a0

    def activity(self, k):
        return self._act[k]

    def arrivals(self, k):
        return self._arr[k].astype(np.int64)


def meta_of(cfg):
    """The parts of a resolved config that a trace depends on."""
    tr = {k: v for k, v in cfg["traffic"].items() if k != "trace"}
    return dict(traffic=json.loads(json.dumps(tr, sort_keys=True, default=str)),
                time=dict(dt_s=cfg["time"]["dt_s"], warmup_h=cfg["time"]["warmup_h"], measure_h=cfg["time"]["measure_h"]))


def save_trace(source, path, steps, meta):
    """Run `source` for `steps` steps and write the trace (compressed)."""
    act = np.empty((steps,) + np.shape(source.activity0())); arr = None
    a0 = np.array(source.activity0(), float); init = np.array(source.initial())
    for k in range(steps):
        act[k] = source.activity(k)
        a = source.arrivals(k)
        if arr is None:
            arr = np.empty((steps,) + a.shape, np.int32)
        arr[k] = a
    dp = getattr(source, "dp", None)
    m = dict(meta, dt=float(source.dt), steps=int(steps),
             lifetime_means_s=[float(h) for h in (dp.dw.H if dp is not None else source.meta["lifetime_means_s"])])
    np.savez_compressed(path, format=np.array(FORMAT), meta=np.array(json.dumps(m, sort_keys=True)),
                        initial=init.astype(np.int32), activity0=a0, activity=act, arrivals=arr)
    return path


def from_session_records(path, traffic, seed, steps, activity="synthetic"):
    """A traffic source built from per-session records (CSV): one row per session with the columns
    arrival_s (from the start of the run), locality and session_type (names from the traffic file), duration_s and
    volume (any unit). Returns a source with the interface above (write it with save_trace).

    Each record becomes a session of the bundle (locality, session type), in a lifetime branch and heaviness type:
      branch     short if duration_s < the geometric mean of the two branch means, else long;
      heaviness  ranked by volume / duration within its session type and cut at the traffic file's type shares, so
                 the type mix matches by construction (units do not matter).
    Arrivals are counted in their simulator step if the session lasts past the step's end; sessions that started
    before t = 0 and are still active then are the initial population. The activity (daily profile x noise) comes
    from the synthetic model of `seed` (records have no activity time series).
    Limitation: the plant ends sessions by its two-branch exponential law, so a record's exact duration is not
    reproduced, only its branch."""
    import csv
    dt = traffic.demand.dt
    locs = list(traffic.locality_names) or [f"l{i}" for i in range(traffic.n_localities)]
    types = [c["name"] for c in getattr(traffic, "session_type_rows", [])] or None
    V = traffic.V; KH = len(traffic.demand.heaviness.p); B = len(traffic.demand.dwell.q)
    n_types = V // len(locs)
    if types is None:
        types = [f"t{i}" for i in range(n_types)]
    H = traffic.demand.dwell.H; cut = float(np.sqrt(H[0] * H[-1]))
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise ValueError(f"{path}: no records")
    for col in ("arrival_s", "locality", "session_type", "duration_s", "volume"):
        if col not in rows[0]:
            raise KeyError(f"{path}: missing column {col!r}")
    v_of = np.empty(len(rows), int); a = np.empty(len(rows)); d = np.empty(len(rows)); rate = np.empty(len(rows))
    for i, r in enumerate(rows):
        try:
            li, ti = locs.index(r["locality"]), types.index(r["session_type"])
        except ValueError:
            raise KeyError(f"{path}, record {i + 1}: unknown locality or session type "
                           f"({r['locality']!r}, {r['session_type']!r}); known: {locs}, {types}") from None
        v_of[i] = li * n_types + ti
        a[i], d[i] = float(r["arrival_s"]), max(float(r["duration_s"]), 1e-9)
        rate[i] = float(r["volume"]) / d[i]
    branch = np.where(d < cut, 0, B - 1)
    heavy = np.zeros(len(rows), int); edges = np.cumsum(traffic.demand.heaviness.p)[:-1]
    for ti in range(n_types):
        idx = np.flatnonzero(v_of % n_types == ti)
        if len(idx):
            q = (np.argsort(np.argsort(rate[idx], kind="stable"), kind="stable") + 0.5) / len(idx)
            heavy[idx] = np.searchsorted(edges, q, side="right")
    arr = np.zeros((steps, V, KH, B), np.int64); init = np.zeros((V, KH, B), np.int64)
    k = np.floor(a / dt).astype(int)
    live = (k >= 0) & (k < steps) & (a + d >= (k + 1) * dt)
    np.add.at(arr, (k[live], v_of[live], heavy[live], branch[live]), 1)
    at0 = (a < 0) & (a + d > 0)
    np.add.at(init, (v_of[at0], heavy[at0], branch[at0]), 1)
    syn = SyntheticSource(traffic, seed)
    act = np.array([syn.activity(j) for j in range(steps)]) if activity == "synthetic" else None

    class _Records:
        def __init__(self):
            self.dt, self.survive, self.dp = dt, syn.survive, syn.dp

        def initial(self):
            return init.copy()

        def activity0(self):
            return syn.activity0()

        def activity(self, j):
            return act[j]

        def arrivals(self, j):
            return arr[j].copy()

    return _Records()
