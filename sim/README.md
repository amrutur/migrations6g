# upfsim: a multi-site user-plane simulator

`upfsim` simulates the user plane of a cellular network across several sites. Sessions arrive, last a while
and end; each is anchored on a UPF instance at a site. The simulator models how SMFs place new sessions, how a
management plane scales each site's pool of UPFs, and how sessions are moved when UPFs are added or retired, or
when a planner asks for it. Policies and controllers are pluggable; the network functions that execute their
decisions are fixed and follow 3GPP's division of roles.

It was written for the paper "Migration Matters Most" (`paper/migration_matters_most.pdf`) and is released so that its
results can be checked and other policies, topologies and traffic tried.

## Quick start

```bash
pip install -e sim
python -m upfsim show sim/configs/examples/quick.yaml                 # the resolved configuration and its jobs
python -m upfsim run  sim/configs/examples/quick.yaml --workers 8     # about a minute per job
python -m upfsim run  sim/configs/examples/quick.yaml --set topology=topology/capped_edge.yaml --seeds 1 2
python -m pytest -n 16 sim/tests                                     # about 4 minutes
```

```python
from upfsim import runner
cfg, jobs, out = runner.prepare("sim/configs/examples/quick.yaml")
row = runner.run_job(jobs[0])            # a dict: p99, peak, inst_h, moves, ... (see the manual, section 5)
```

## What is in a run

```
traffic      who arrives, with what session type, heaviness and lifetime; activity over the day     (a YAML file)
topology     sites, UPF slots and capacities, access latencies, migration costs                     (a YAML file)
   │
decision makers (pluggable)  ──►  decisions (data objects)
   placement planner    JWQ, TWO-TIER, greedy migration, risk bias, scripted plans    weights, moves
   count controller     REACT, HPA, MPC-E, MPC-D, MPC-J, SLOW, RATCHET, scripted       serving UPFs per site
   │
network functions (fixed)
   SMFs                 place each new session by the standard rule (weights, load, eligibility)
   lifecycle            boot, fill a new UPF, drain and evacuate a closing one; rate-limited moves
   │
plant                   sessions per class and UPF, session ends, load (session term, throughput, bursts)
   ▲
reports                 what decision makers see: load reports, delayed usage reports (no access to the plant)
```

A planner or controller never selects UPFs or moves sessions itself: it returns a `Decision`, and the network
executes it. One object may serve as both placement planner and count controller.

## Layout

```
sim/
  configs/
    defaults.yaml          every simulator parameter, with its meaning (one file)
    traffic/paper2.yaml    the paper's traffic: six session types on four localities
    topology/              four_sites.yaml (the paper's region), capped_edge.yaml, ring_of_rings.yaml
    examples/              small runs
  src/upfsim/
    config.py runner.py cli.py registry.py     configuration, sweeps, command line, policy and controller keys
    traffic.py demand.py traffic_source.py     traffic spec, the demand model, traffic sources and traces
    topology.py world.py                       topology; Scenario = traffic + topology + eligibility + time
    streams.py                                 named random streams
    engine.py                                  Simulation: builds the parts and runs the steps
    context.py plant.py lifecycle.py migration.py reports.py placer.py measure.py   the parts of a run
    obs.py decisions.py                        what decision makers see, and what they return
    smf.py placement.py count.py joint_mpc.py forecast.py mpc_core.py scripted.py   network functions, policies
    interfaces.py                              each network interface, with its standards status
    analysis/                                  paired equal-instance-hours comparisons, tuning, the oracle
  docs/Usage_Manual.md     how to configure, run, read results and add a policy
  tests/                   pytest; tests/golden: 18 runs whose results must not change unnoticed
```

Further documents: `docs/workload_model.md` (the traffic model) and `docs/design/oracle_formulation.md` (the
full-information lower bound).

## Standard and proposed interfaces

Every point where a decision maker acts on, or learns from, the network is listed in `src/upfsim/interfaces.py`
with an id and its standards status: **STANDARD** (normative 3GPP or ETSI NFV text exists; the clause is cited),
**STANDARD-PARTIAL**, or **DRAFT-STANDARD-PROPOSAL** (assumed by the simulator, not yet specified: the relocation
request, transparent intra-site transfer, fill on scale-out, scale-in refusal feedback). The code marks each use
with `[IF:<id>]`, and a test keeps the markers and the registry in step. `python -m upfsim interfaces` prints the
table. The lifecycle presets `standards` and `standards_fill` use only standard primitives to change sessions.

## Reproducibility

- A run is determined by its resolved configuration and seed. Every random draw comes from a named stream of
  the seed (`streams.py`), so the traffic is the same for every policy and topology run with that seed.
- Every result row records the configuration name, a digest of the resolved configuration, the `upfsim` version
  and the git revision.
- Traffic can be saved as a trace and replayed (`upfsim trace`), or imported from per-session records
  (`upfsim import-sessions`); topologies can be imported from GraphML (`upfsim import-graphml`).
- The paper's configurations and analysis are in the repository's `docs/analysis/`.

## Versions

| Version | Change |
|---|---|
| 6.0 | release refactor: layered parts, traffic and topology files, access-latency eligibility, named random streams and traces, one interface per decision maker, decisions as data, scripted plans, the oracle (results statistically equal to 5.x, not bit-identical) |
| 5.x | the paper's sweeps (v5, v6, v6.1): report-mode information, SMF/advisory split, YAML configurations |
