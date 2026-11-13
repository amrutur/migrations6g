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
  reactive, HPA-style and model-predictive count controllers;
- every **configuration** of the paper's experiments, and the **raw results** (one JSON row per simulation run);
- the **analysis** that turns the raw results into every number in the paper, and the figure script;
- **HPC scripts** (PBS and SLURM) and a single-machine runner to rerun the experiments;
- documentation of the simulator, the workload model and the **standards capability matrix** (what 3GPP and
  ETSI NFV specify for session migration, and what is missing) for future standards work.

## Quick start

```bash
conda env create -f environment.yml && conda activate migrations6g
pip install -e sim
python -m pytest -n 8 sim/tests                     # about 5 min with 8 workers
python -m upfsim run sim/configs/examples/quick.yaml --workers 3   # a 1-minute example run
```

Or with pip only: `pip install -e "sim[test]" matplotlib`.

## Reproducing the paper

Three levels, from seconds to a cluster run; [`REPRODUCE.md`](REPRODUCE.md) maps every table and figure to
its source.

1. **Every number from the saved results** (about a minute):
   `python -m upfsim.analysis.v6 > report.md` regenerates [`paper/results_report.md`](paper/results_report.md)
   byte for byte; `python docs/figures/make_paper2_fig.py` redraws Figure 1.
2. **Spot checks on one machine**: rerun single configurations or seeds with `python -m upfsim run <config>
   --workers N`, or a few cells of a sweep with `hpc/run_local.sh`.
3. **The full sweeps on a cluster**: about 30,000 simulation jobs (minutes to an hour each); see
   [`hpc/README.md`](hpc/README.md).

**Determinism.** A run is fully determined by its configuration and seed on a given machine, but runs are not
bit-identical across machines (numerical libraries differ, and one flipped integer decision makes a
trajectory diverge). The paper therefore pairs every comparison with references from the same machine. A rerun
on other hardware reproduces the paper's conclusions and intervals, not its exact digits.

## Layout

| Path | Contents |
|---|---|
| `sim/src/upfsim/` | the simulator package (engine, demand plant, SMF, planners, controllers, runner, CLI, analysis) |
| `sim/tests/` | unit and regression tests |
| `sim/configs/defaults.yaml` | every parameter with its default and meaning |
| `sim/configs/paper2/v6/` | the paper's experiments (tier lists for the cluster; `extra/` single-machine scripts) |
| `sim/configs/paper2/v6_1/` | rerun of the routine-migration experiments and the confirmation runs (see below) |
| `cluster/outputs/paper2/v6*/` | raw results, one JSON file per configuration |
| `docs/figures/` | figure script and the data of workstation-only runs (traces, fill diagnostics) |
| `hpc/` | PBS and SLURM job scripts, single-machine runner, guide |
| `docs/` | usage manual, workload model, standards capability matrix |
| `paper/` | preprint, Figure 1, the generated results report |

**Two result sets.** `v6` holds the full sweep (48 configurations). `v6_1` reruns the nine configurations that
contain routine migration after a correction to how unclassified sessions are dealt to receiving UPFs, plus
two identity configurations showing that the other `v6` results are unchanged bit for bit, and the direct
confirmation runs. The analysis reads `v6_1` where it exists and `v6` otherwise; section 10 of the report
documents the comparison.

## License

Code: [Apache License 2.0](LICENSE). Results, configurations' documentation, figures and the preprint:
[CC BY 4.0](LICENSE-data.md). The activity-noise parameters were fitted to the Telecom Italia Big Data
Challenge Milan dataset; no data from that dataset is redistributed here.

## Citation

See [`CITATION.cff`](CITATION.cff).
