#!/bin/bash
# Run one Python script from the repository on one node, e.g. the confirmation runs, which need the sweep's rows:
#   J=$(sbatch --parsable --export=ALL,LIST=docs/analysis/configs/paper2/v6_1/v6_1.list --array=1-11 hpc/slurm/upfsim_batch.slurm)
#   sbatch --dependency=afterok:$J --export=ALL,SCRIPT=docs/analysis/configs/paper2/v6_1/extra/confirm.py hpc/slurm/upfsim_script.slurm
#SBATCH --job-name=upfsim-script
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=cluster/outputs/paper2/upfsim_script_%j.log
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
: "${SCRIPT:?pass the script, e.g. --export=ALL,SCRIPT=docs/analysis/configs/paper2/v6_1/extra/confirm.py}"
WORKERS="${WORKERS:-60}"
PY="${PY:-python}"

mkdir -p cluster/outputs/paper2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}/sim/src:${PYTHONPATH:-}"

echo "=== $(hostname)  $(date)  script $SCRIPT  workers $WORKERS"
echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" "$SCRIPT" --workers "$WORKERS"
echo "=== done $(date)"
