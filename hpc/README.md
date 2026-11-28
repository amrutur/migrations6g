# Running the experiments on an HPC cluster

Each experiment is a YAML configuration that expands to jobs (policy × controller × target × seed; one
simulation each). A **list file** names the configurations of a tier, and an **array job** runs one
configuration per element on one node, with one single-threaded worker process per core. Results are written
to the `output` path in each configuration (`cluster/outputs/paper2/...`). Scripts are provided for PBS
(`hpc/pbs/`) and SLURM (`hpc/slurm/`); adjust the queue or partition, cores, memory and walltime to your
cluster (about 0.75 GB per worker; numerical libraries must stay single-threaded, which the scripts enforce).

## The paper's runs

| Stage | List | Elements | Jobs | Walltime per element |
|---|---|---|---|---|
| v6 tier 1: count control, lifecycle, required capability | `docs/analysis/configs/paper2/v6/tier1.list` | 15 | 4,750 | 8 h |
| v6 tier 2: capped edge site, mixed fleet | `docs/analysis/configs/paper2/v6/tier2.list` | 8 | 4,980 | 12 h |
| v6 tier 3: stale views, lifetimes, routine scope, MPC-J | `docs/analysis/configs/paper2/v6/tier3.list` | 7 | 8,330 | 12 h |
| v6 tier 4: sensitivities | `docs/analysis/configs/paper2/v6/tier4.list` | 10 | 4,340 | 8 h |
| v6 tier 5: oracle, standards-compatible, hysteresis, fill 2×2, short sessions | `docs/analysis/configs/paper2/v6/tier5.list` | 8 | 2,420 | 8 h |
| v6.1: routine-migration rerun + identity checks | `docs/analysis/configs/paper2/v6_1/v6_1.list` | 11 | 4,970 | 12 h |
| v6.2: capped edge site, slot-aware placement | `docs/analysis/configs/paper2/v6_2/v6_2.list` | 6 | 420 | 8 h |
| v6.2 direct runs (after the v6.2 array) | script `docs/analysis/configs/paper2/v6_2/extra/confirm.py` | 1 | 50 | 6 h |
| v6.1 confirmation runs (after the v6.1 array) | script `docs/analysis/configs/paper2/v6_1/extra/confirm.py` | 1 | 100 | 6 h |

Walltimes are for 60 workers on a 64-core node; the slowest jobs (LP-planned migration at the capped site) take
35–60 min each. The v6 tiers are independent and can run at once. The confirmation stage interpolates each
policy's measured target sweep, so it needs the v6.1 rows (and the v6 count and capped-placement rows) first.
Note that `v6_1` supersedes the nine `v6` configurations it reruns; there is no need to run those nine in v6.

## PBS

```bash
mkdir -p cluster/outputs/paper2/v6 cluster/outputs/paper2/v6_1
for t in 1 2 3 4 5; do
  n=$(grep -v '^#' docs/analysis/configs/paper2/v6/tier$t.list | grep -c .)
  qsub -v LIST=docs/analysis/configs/paper2/v6/tier$t.list,PY=$(which python) -J 1-$n -l walltime=12:00:00 hpc/pbs/upfsim_batch.pbs
done
J=$(qsub -v LIST=docs/analysis/configs/paper2/v6_1/v6_1.list,PY=$(which python) -J 1-11 -l walltime=12:00:00 hpc/pbs/upfsim_batch.pbs)
qsub -v SCRIPT=docs/analysis/configs/paper2/v6_1/extra/confirm.py,PY=$(which python) -W depend=afterok:$J hpc/pbs/upfsim_script.pbs
```

## SLURM

```bash
mkdir -p cluster/outputs/paper2/v6 cluster/outputs/paper2/v6_1
for t in 1 2 3 4 5; do
  n=$(grep -v '^#' docs/analysis/configs/paper2/v6/tier$t.list | grep -c .)
  sbatch --export=ALL,LIST=docs/analysis/configs/paper2/v6/tier$t.list --array=1-$n hpc/slurm/upfsim_batch.slurm
done
J=$(sbatch --parsable --export=ALL,LIST=docs/analysis/configs/paper2/v6_1/v6_1.list --array=1-11 hpc/slurm/upfsim_batch.slurm)
sbatch --dependency=afterok:$J --export=ALL,SCRIPT=docs/analysis/configs/paper2/v6_1/extra/confirm.py hpc/slurm/upfsim_script.slurm
```

## One machine

`hpc/run_local.sh <list> [workers] [first] [last]` runs list entries in sequence, detached, logging to
`runs/`. A single configuration: `python -m upfsim run <config.yaml> --workers N` (`--dry-run` counts jobs;
`--seeds 1 2` and `--set sweep.target=[48]` restrict it).

## Checking a run

Every row carries `config`, `config_digest`, `git` and `upfsim` (version) fields; failed jobs carry `error`
and `tb` instead of results, and the sweep continues. Optimizer fallbacks are counted in each row's `solver`
field. After a run: `python docs/analysis/paper2/v6.py > report.md`.

Runs are deterministic per machine but not bit-identical across machines; compare policies only with
references run on the same machine (the analysis does this when all rows come from one cluster).
