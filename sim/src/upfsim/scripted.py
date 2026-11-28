"""Scripted decisions: replay a stored plan instead of deciding online.

A Plan holds, per control epoch k (t = k x epoch_s), the serving UPFs wanted per site, and optionally the split of
each bundle's new sessions over the sites. Plans come from a recorded run (`Recording` wraps any count controller),
from an offline optimizer (the oracle's replay), or from any other tool that writes the file.

    Scripted(plan)            a count controller: at epoch k it asks for plan.counts[k] (-1: no request)
    ScriptedPlacement(plan)   a placement planner: at epoch k it advises plan.site_shares[k]; the SMFs execute site
                              shares by the standard rule (the site furthest behind its share, then the least
                              loaded UPF within it), as for MPC-J
    Recording(controller)     a count controller that delegates and records every decision; recording.plan(w)

Plan file (.npz): format, epoch_s, counts (E, S) int32, initial (M,) bool, site_shares (E, V, S) or absent,
class_shares (E, C, B, S) or absent (a full-information plan: the split per hidden class and lifetime branch), meta
(JSON). Moves are not part of a plan yet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .placement import Planner
from .decisions import CountDecision, Decision, PlacementAdvice

FORMAT = "upfsim-plan-1"


@dataclass
class Plan:
    epoch_s: float
    counts: np.ndarray                 # (E, S) serving UPFs wanted per site at epoch k; -1 = no request
    initial: np.ndarray                # (M,) bool: UPFs serving at the start
    site_shares: np.ndarray = None     # (E, V, S) split of each bundle's new sessions over the sites, or None
    class_shares: np.ndarray = None    # (E, C, B, S) full-information split per hidden class and lifetime branch
    #                                    (an oracle's plan; when present it is used in place of site_shares)
    meta: dict = field(default_factory=dict)

    def epoch_index(self, t):
        return min(int(round(t / self.epoch_s)), len(self.counts) - 1)

    def save(self, path):
        arrays = dict(format=np.array(FORMAT), epoch_s=np.array(self.epoch_s), counts=self.counts.astype(np.int32),
                      initial=self.initial.astype(bool), meta=np.array(json.dumps(self.meta, sort_keys=True)))
        if self.site_shares is not None:
            arrays["site_shares"] = self.site_shares
        if self.class_shares is not None:
            arrays["class_shares"] = self.class_shares.astype(np.float32)
        np.savez_compressed(path, **arrays)
        return path

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        return Plan(float(z["epoch_s"]), z["counts"].astype(int), z["initial"].astype(bool),
                    z["site_shares"] if "site_shares" in z.files else None,
                    z["class_shares"].astype(float) if "class_shares" in z.files else None, json.loads(str(z["meta"])))

    def check(self, w):
        S = int(w.upf_site.max()) + 1
        if self.counts.shape[1] != S or len(self.initial) != w.M:
            raise ValueError(f"plan for {self.counts.shape[1]} sites and {len(self.initial)} UPFs; the scenario has "
                             f"{S} sites and {w.M} UPFs")
        if self.site_shares is not None and self.site_shares.shape[1:] != (w.V, S):
            raise ValueError(f"plan site shares of shape {self.site_shares.shape[1:]}; the scenario has {(w.V, S)}")


class Scripted:
    """Count controller that replays plan.counts."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.name = "scripted" + (f"({plan.meta['source']})" if plan.meta.get("source") else "")
        self.target = plan.meta.get("target")           # the load level the lifecycle's scale-in check uses

    def initial(self, w):
        self.plan.check(w)
        return self.plan.initial.copy()

    def decide(self, obs, w):
        row = self.plan.counts[self.plan.epoch_index(obs.t)]
        return Decision(counts=CountDecision({s: int(d) for s, d in enumerate(row) if d >= 0}))


class ScriptedPlacement(Planner):
    """Placement planner that advises plan.site_shares."""
    name = "scripted-sites"

    def __init__(self, plan: Plan):
        if plan.site_shares is None:
            raise ValueError("the plan has no site shares")
        self.script = plan

    def reset(self, w, rng, K):
        super().reset(w, rng, K)
        self.script.check(w)

    def _advice(self, k):
        cs = self.script.class_shares
        return PlacementAdvice(site_weights=self.script.site_shares[k], class_site_weights=None if cs is None else cs[k])

    def initial_advice(self):
        return self._advice(0)

    def plan(self, obs, n):
        return Decision(placement=self._advice(self.script.epoch_index(obs.t)))


class Recording:
    """A count controller that delegates to `controller` and records its decisions (a controller that also
    advises placement, MPC-J, is not supported: its advice would not be recorded)."""

    def __init__(self, controller):
        if isinstance(controller, Planner):
            raise TypeError("Recording does not record placement advice (MPC-J)")
        self.c, self.name = controller, controller.name
        self.decisions = []                                        # (t, {site: count})

    def initial(self, w):
        self.init = np.asarray(self.c.initial(w), bool).copy()
        return self.init

    def decide(self, obs, w):
        d = self.c.decide(obs, w)
        self.decisions.append((obs.t, dict(d.counts.serving)))
        return d

    def plan(self, w, epoch_s=60.0, meta=None):
        S = int(w.upf_site.max()) + 1
        E = int(round(self.decisions[-1][0] / epoch_s)) + 1 if self.decisions else 1
        counts = np.full((E, S), -1, int)
        for t, d in self.decisions:
            for s, v in d.items():
                counts[int(round(t / epoch_s)), s] = v
        return Plan(epoch_s, counts, self.init.copy(), None, meta=dict(meta or {}, source=self.name))
