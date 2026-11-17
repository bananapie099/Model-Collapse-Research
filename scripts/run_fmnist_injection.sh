#!/bin/bash
# Experiment 7, strategy 1: real data injection on Fashion-MNIST, x = 0.05, 0.10, 0.25, 0.50, seeds 0-4, G = 20, n = 10,000,
# 50 epochs. x = 0 and x = 1 are the stage 1 runs no_prevention and fresh_real.
#
# Usage (from the repository root); detached from the terminal, so closing it (or Claude Code) does not stop the runs:
#   mkdir -p logs/fmnist && nohup setsid bash scripts/run_fmnist_injection.sh > logs/fmnist/injection.log 2>&1 &
# Safe to rerun after an interruption (shutdown, crash): finished seeds are skipped and interrupted seeds continue from
# their last finished generation (seed{N}/checkpoint.pkl), with identical results. Keep THREADS the same.
# Environment variables (optional): PYTHON (default python3), PARALLEL (default 3), THREADS (default 4),
# SEEDS (default "0 1 2 3 4"), FRACS (default "0.05 0.10 0.25 0.50"), GENERATIONS (default 20).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
PARALLEL=${PARALLEL:-3}
THREADS=${THREADS:-4}
SEEDS=${SEEDS:-"0 1 2 3 4"}
FRACS=${FRACS:-"0.05 0.10 0.25 0.50"}
GENERATIONS=${GENERATIONS:-20}
export PYTHON THREADS GENERATIONS OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
mkdir -p logs/fmnist

echo "start $(date '+%F %T'): x [$FRACS], seeds [$SEEDS], G=$GENERATIONS, $PARALLEL processes x $THREADS threads"
t0=$(date +%s)
# One job per (x, seed), seed-major order so all x of a seed finish close together.
for seed in $SEEDS; do for x in $FRACS; do echo "$x $seed"; done; done |
  xargs -P "$PARALLEL" -L 1 sh -c '"$PYTHON" -u scripts/run_fmnist.py --strategy real_data_injection --frac "$0" \
      --seeds "$1" -G "$GENERATIONS" -n 10000 --epochs 50 --threads "$THREADS" \
      >> "logs/fmnist/injection_x$0_seed$1.log" 2>&1 && echo "done x=$0 seed $1 $(date +%T)"'
echo "end $(date '+%F %T'): wall time $(( $(date +%s) - t0 )) s"
