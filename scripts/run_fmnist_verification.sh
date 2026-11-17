#!/bin/bash
# Experiment 7, strategy 3: multi-agent verification on Fashion-MNIST. Conditions (in priority order), seeds 0-4,
# G = 20, n = 10,000, 50 epochs:
#   1  fixed, K = 3, majority, q = 0.05 (main condition)
#   2  fixed, K = 3, all, q = 0.05
#   3  fixed, K = 3, any, q = 0.05
#   4  fixed, K = 3, majority, q = 0.05, plus 10% fresh real data
#   5  peer, K = 3, majority, q = 0.05 (optional: CONDITIONS="1 2 3 4 5")
# Results in results/fmnist/verification/<condition>/ (or OUT_ROOT/<condition>/ if OUT_ROOT is set).
#
# Usage (from the repository root); detached from the terminal, so closing it (or Claude Code) does not stop the runs:
#   mkdir -p logs/fmnist && nohup setsid bash scripts/run_fmnist_verification.sh > logs/fmnist/verification.log 2>&1 &
# Safe to rerun after an interruption: finished seeds are skipped and interrupted seeds continue from their last
# finished generation (seed{N}/checkpoint.pkl), with identical results. Keep THREADS the same.
# Environment variables (optional): PYTHON (default python3), PARALLEL (default 3), THREADS (default 4),
# SEEDS (default "0 1 2 3 4"), CONDITIONS (default "1 2 3 4"), JOBS, GENERATIONS (default 20), OUT_ROOT, LOG_DIR
# (default logs/fmnist).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
PARALLEL=${PARALLEL:-3}
THREADS=${THREADS:-4}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CONDITIONS=${CONDITIONS:-"1 2 3 4"}
GENERATIONS=${GENERATIONS:-20}
OUT_ROOT=${OUT_ROOT:-}
LOG_DIR=${LOG_DIR:-logs/fmnist}
export PYTHON THREADS GENERATIONS OUT_ROOT LOG_DIR OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  OPENBLAS_NUM_THREADS=$THREADS
mkdir -p "$LOG_DIR"

condition_args() {
  case $1 in
    1) echo "--verifier fixed --k 3 --rule majority --q 0.05" ;;
    2) echo "--verifier fixed --k 3 --rule all --q 0.05" ;;
    3) echo "--verifier fixed --k 3 --rule any --q 0.05" ;;
    4) echo "--verifier fixed --k 3 --rule majority --q 0.05 --frac 0.1" ;;
    5) echo "--verifier peer --k 3 --rule majority --q 0.05" ;;
    *) echo "unknown condition $1" >&2; exit 1 ;;
  esac
}
export -f condition_args

echo "start $(date '+%F %T'): conditions [$CONDITIONS], seeds [$SEEDS], jobs [${JOBS:-}], G=$GENERATIONS, $PARALLEL processes x $THREADS threads"
t0=$(date +%s)
# One job per (condition, seed), seed-major order so all conditions of a seed finish close together.
# JOBS (optional) overrides SEEDS x CONDITIONS with an explicit list of "condition seed" pairs separated by commas,
# e.g. JOBS="1 0,4 0,2 0".
if [ -n "${JOBS:-}" ]; then echo "$JOBS" | tr ',' '\n' | sed 's/^ *//; /^$/d'
else for seed in $SEEDS; do for c in $CONDITIONS; do echo "$c $seed"; done; done; fi |
  xargs -P "$PARALLEL" -L 1 bash -c 'args=$(condition_args "$0"); name=$(echo "$args" |
      sed -E "s/--verifier ([a-z]+) --k ([0-9]+) --rule ([a-z]+) --q ([0-9.]+)( --frac ([0-9.]+))?/\1_k\2_\3_q\4_real\6/; s/_real$//");
    out=(); [ -n "$OUT_ROOT" ] && out=(--out "$OUT_ROOT/$name");
    "$PYTHON" -u scripts/run_fmnist.py --strategy verification $args --seeds "$1" -G "$GENERATIONS" -n 10000 \
      --epochs 50 --threads "$THREADS" "${out[@]}" >> "$LOG_DIR/verification_${name}_seed$1.log" 2>&1 &&
    echo "done $name seed $1 $(date +%T)"'
echo "end $(date '+%F %T'): wall time $(( $(date +%s) - t0 )) s"
