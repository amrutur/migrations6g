#!/bin/bash
# upfsim sweep on SLURM: one array task = one YAML config (the N-th non-comment line of LIST), run on one node with
# WORKERS single-threaded worker processes. Submit from the repository root, e.g.
#   sbatch --export=ALL,LIST=docs/analysis/configs/paper2/v6/tier1.list --array=1-15 hpc/slurm/upfsim_batch.slurm
# Adjust partition, account, cores and time to your cluster; about 0.75 GB of memory per worker.
#SBATCH --job-name=upfsim
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=cluster/outputs/paper2/upfsim_%A_%a.log
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
: "${LIST:?pass the config list, e.g. --export=ALL,LIST=docs/analysis/configs/paper2/v6/tier1.list}"
IDX="${SLURM_ARRAY_TASK_ID:-1}"
WORKERS="${WORKERS:-60}"
PY="${PY:-python}"                       # the environment's python (conda activate migrations6g first)

mkdir -p cluster/outputs/paper2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}/sim/src:${PYTHONPATH:-}"

echo "=== $(hostname)  $(date)  array index $IDX  workers $WORKERS"
echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "config: $(grep -v '^[[:space:]]*#' "$LIST" | grep -v '^[[:space:]]*$' | sed -n "${IDX}p")"
"$PY" -m upfsim batch --list "$LIST" --index "$IDX" --workers "$WORKERS"
echo "=== done $(date)"
