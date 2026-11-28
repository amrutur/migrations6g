# migrations6g

Code, configurations and results for the paper **"Migration Matters Most: What Decides Energy and Overload in
Multi-Site Cellular User Planes"** (preprint: [`paper/migration_matters_most.pdf`](paper/migration_matters_most.pdf)).

The paper asks what decides energy and overload when a cellular operator runs its user plane as a fleet of
user-plane functions (UPFs) across sites, and where optimization and forecasting pay over good greedy rules.
Its answer, within the regimes modelled: the capability to **move established sessions into new UPFs** decides
whether energy-saving scale-in works at all; given it, greedy placement and reactive scaling are good enough.

This repository contains everything needed to check and extend that answer:

- **`upfsim`**, a session-level simulator of multi-site UPF placement, instance count and session migration,
  with an explicit information structure (what each decision maker can know, and when), the lifecycle
  procedure (fill-assist, drain, evacuation) shared by every policy, greedy and LP placement planners,
  reactive, HPA-style and model-predictive count controllers. Traffic and topology are YAML files, so other
  regions, site graphs and session mixes can be tried without touching the code;
- every **configuration** of the paper's experiments, and the **raw results** (one JSON row per simulation run);
- the **analysis** that turns the raw results into every number in the paper, and the figure script;
- **HPC scripts** (PBS and SLURM) and a single-machine runner to rerun the experiments;
- documentation of the simulator, the workload model and the **standards capability matrix** (what 3GPP and
  ETSI NFV specify for session migration, and what is missing) for future standards work.

## Quick start

```bash
conda env create -f environment.yml && conda activate migrations6g
pip install -e sim
python -m pytest -n 16 sim/tests                    # about 4 min with 16 workers
python -m upfsim run sim/configs/examples/quick.yaml --workers 3   # a 1-minute example run
```

Or with pip only: `pip install -e "sim[test]" matplotlib`.

## Trying another topology or traffic mix

A run combines a traffic file (who arrives, and how active they are) with a topology file (sites, UPF slots,
links, access latencies, migration costs). Both are described in the
[usage manual](sim/docs/Usage_Manual.md), sections 3 and 4.

```bash
ls sim/configs/topology sim/configs/traffic                          # the files that ship with the simulator
python -m upfsim run sim/configs/examples/quick.yaml --set topology=topology/capped_edge.yaml
python -m upfsim run sim/configs/examples/quick.yaml --set topology.sites.0.slots=8   # patch one value
python -m upfsim import-graphml network.graphml --out my_topology.yaml               # e.g. Internet Topology Zoo
```

- `topology/four_sites.yaml` is the paper's region and `capped_edge.yaml` its capped edge site.
  `ring_of_rings.yaml` is a generated family (`clique`, `chain`, `ring`, `ring_of_rings`), and
  `hier_small.yaml` with `traffic/hier_small.yaml` is a small national hierarchy. The last two are examples
  beyond the paper; no result in the paper uses them.
- Runs with the same seed see the same traffic under any policy and any topology, so comparisons are paired.
- To add a placement planner or a count controller, see section 9 of the manual. `python -m upfsim interfaces`
  lists each interface a decision maker uses, with its standards status.
- `upfsim.analysis.oracle` computes a full-information lower bound for a configuration
  ([formulation](docs/design/oracle_formulation.md)). At the paper's problem size it needs NVIDIA cuOpt on a
  GPU, which is not in `environment.yml`; small cases solve with HiGHS.

## Reproducing the paper

Three levels, from seconds to a cluster run; [`REPRODUCE.md`](REPRODUCE.md) maps every table and figure to
its source.

1. **Every number from the saved results** (about a minute):
   `python docs/analysis/paper2/v6.py > report.md` regenerates [`paper/results_report.md`](paper/results_report.md)
   byte for byte; `python docs/figures/make_paper2_fig.py` redraws Figure 1.
2. **Spot checks on one machine**: rerun single configurations or seeds with `python -m upfsim run <config>
   --workers N`, or a few cells of a sweep with `hpc/run_local.sh`.
3. **The full sweeps on a cluster**: about 30,000 simulation jobs (minutes to an hour each); see
   [`hpc/README.md`](hpc/README.md).

**Version 2.0.0 and the paper's digits.** The saved `v6` and `v6_1` results were produced by release 1.0.0 (`upfsim` 5.x);
the `v6_2` results (the capped edge site, Sec. VII-D) by this release. This
release contains the restructured simulator (`upfsim` 6.0), which draws its random numbers from named streams,
so a rerun does not give the same trajectories as the saved `v6` and `v6_1` rows. Level 1 above is unaffected: the analysis
reproduces the paper's numbers from the saved results. For levels 2 and 3, rerun each
result set with the code that produced it: tag `v1.0.0` for `v6` and `v6_1`, tag `v2.0.0` (this release) for `v6_2`. The paper's configurations here are converted to the current keys and run on 6.0; the
full sweep has not been rerun on it.

**Determinism.** A run is fully determined by its configuration and seed on a given machine, but runs are not
bit-identical across machines (numerical libraries differ, and one flipped integer decision makes a
trajectory diverge). The paper therefore pairs every comparison with references from the same machine. A rerun
on other hardware reproduces the paper's conclusions and intervals, not its exact digits.

## Layout

| Path | Contents |
|---|---|
| `sim/src/upfsim/` | the simulator package; [`sim/README.md`](sim/README.md) describes its parts |
| `sim/tests/` | unit and regression tests |
| `sim/configs/defaults.yaml` | every simulator parameter with its default and meaning |
| `sim/configs/traffic/`, `sim/configs/topology/` | traffic and topology files |
| `sim/docs/Usage_Manual.md` | how to configure and run, read results, and add a policy |
| `docs/analysis/paper2/` | the analysis that turns the raw results into the paper's numbers |
| `docs/analysis/configs/paper2/v6/` | the paper's experiments (tier lists for the cluster; `extra/` single-machine scripts) |
| `docs/analysis/configs/paper2/v6_1/` | rerun of the routine-migration experiments and the confirmation runs (see below) |
| `docs/analysis/configs/paper2/v6_2/` | the capped edge site with slot-aware placement, and its direct runs (see below) |
| `cluster/outputs/paper2/v6*/` | raw results, one JSON file per configuration |
| `docs/figures/` | figure script and the data of workstation-only runs (traces, fill diagnostics) |
| `hpc/` | PBS and SLURM job scripts, single-machine runner, guide |
| `docs/` | workload model, standards capability matrix, oracle formulation |
| `paper/` | preprint, Figure 1, the generated results report |

**Three result sets.** `v6` holds the full sweep (48 configurations). `v6_1` reruns the nine configurations that
contain routine migration after a correction to how unclassified sessions are dealt to receiving UPFs, plus
two identity configurations showing that the other `v6` results are unchanged bit for bit, and the direct
confirmation runs. The analysis reads `v6_1` where it exists and `v6` otherwise; section 10 of the report
documents the comparison. `v6_2` holds the capped edge site with slot-aware placement (six configurations and
five direct runs at the reference's instance-hours); section 12 of the report gives the numbers of Sec. VII-D.

## License

Code: [Apache License 2.0](LICENSE). Results, configurations' documentation, figures and the preprint:
[CC BY 4.0](LICENSE-data.md). The activity-noise parameters were fitted to the Telecom Italia Big Data
Challenge Milan dataset; no data from that dataset is redistributed here.

## Citation

See [`CITATION.cff`](CITATION.cff).
