#!/bin/bash
# Stage 1 of the Fashion-MNIST testbed: no prevention and fresh real data, seeds 0-4, G = 20, n = 10,000, 50 epochs.
#
# Usage (from the repository root); detached from the terminal, so closing it (or Claude Code) does not stop the runs:
#   mkdir -p logs/fmnist && nohup setsid bash scripts/run_fmnist_stage1.sh > logs/fmnist/stage1.log 2>&1 &
# Safe to rerun after an interruption (shutdown, crash): finished seeds are skipped and interrupted seeds continue from
# their last finished generation (seed{N}/checkpoint.pkl), with identical results. Keep THREADS the same.
# Environment variables (optional): PYTHON (default python3), PARALLEL (default 3), THREADS (default 4),
# SEEDS (default "0 1 2 3 4"), CONDITIONS (default "no_prevention fresh_real"; any --strategy of run_fmnist.py or a
# condition name such as provenance_trained_r0.5, quality_conf_keep0.5, retrieval_uniform_m10000_frac0.25_s0.5 or
# real_reuse_injection0.25), TAG (log file prefix, default stage1).
# Provenance filtering (stage 2):
#   CONDITIONS=provenance_trained_r0.5 TAG=provenance nohup setsid bash scripts/run_fmnist_stage1.sh \
#     > logs/fmnist/provenance.log 2>&1 &
# Quality filtering (stage 2; on macOS, which has no setsid, use "nohup caffeinate -i bash ..."):
#   CONDITIONS=quality_conf_keep0.5 TAG=quality PARALLEL=2 nohup setsid bash scripts/run_fmnist_stage1.sh \
#     > logs/fmnist/quality.log 2>&1 &
# Retrieval anchoring (stage 2), then its direct-reuse baseline (one launch per condition, so all seeds of the first
# condition finish first):
#   (CONDITIONS=retrieval_uniform_m10000_frac0.25_s0.5 TAG=retrieval PARALLEL=2 bash scripts/run_fmnist_stage1.sh; \
#    CONDITIONS=real_reuse_injection0.25 TAG=retrieval PARALLEL=2 bash scripts/run_fmnist_stage1.sh) \
#     > logs/fmnist/retrieval.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
PARALLEL=${PARALLEL:-3}
THREADS=${THREADS:-4}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CONDITIONS=${CONDITIONS:-"no_prevention fresh_real"}
TAG=${TAG:-stage1}
export PYTHON THREADS TAG OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
mkdir -p logs/fmnist

echo "start $(date '+%F %T'): conditions [$CONDITIONS], seeds [$SEEDS], $PARALLEL processes x $THREADS threads"
t0=$(date +%s)
# One job per (condition, seed), seed-major order so both conditions of a seed finish close together.
for seed in $SEEDS; do for c in $CONDITIONS; do echo "$c $seed"; done; done |
  xargs -P "$PARALLEL" -L 1 sh -c '"$PYTHON" -u scripts/run_fmnist.py --strategy "$0" --seeds "$1" -G 20 -n 10000 \
      --epochs 50 --threads "$THREADS" >> "logs/fmnist/${TAG}_$0_seed$1.log" 2>&1 && echo "done $0 seed $1 $(date +%T)"'
echo "end $(date '+%F %T'): wall time $(( $(date +%s) - t0 )) s"
