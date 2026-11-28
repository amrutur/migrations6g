#!/bin/bash
# Run the configs of a list file one after another on this machine, detached from the terminal, with a log.
#   hpc/run_local.sh docs/analysis/configs/paper2/v6/tier1.list [WORKERS] [FIRST] [LAST]
# runs list entries FIRST..LAST (default: all) with WORKERS processes (default: number of cores - 2).
# Progress: tail -f runs/<list name>.log
set -euo pipefail
LIST="$1"; WORKERS="${2:-$(( $(nproc) - 2 ))}"
N=$(grep -v '^[[:space:]]*#' "$LIST" | grep -vc '^[[:space:]]*$')
FIRST="${3:-1}"; LAST="${4:-$N}"
mkdir -p runs; LOG="runs/$(basename "$LIST" .list).log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/sim/src:${PYTHONPATH:-}"
PY="${PY:-python}"
setsid nohup bash -c "for i in \$(seq $FIRST $LAST); do echo \"=== entry \$i \$(date)\"; \
  $PY -m upfsim batch --list '$LIST' --index \$i --workers $WORKERS || echo \"entry \$i FAILED\"; done; \
  echo '=== all done'" > "$LOG" 2>&1 < /dev/null &
echo "running entries $FIRST..$LAST of $LIST with $WORKERS workers; log: $LOG"
