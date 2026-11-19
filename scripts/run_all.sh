#!/bin/bash
# Final reproducible rerun of Experiments 1-6 (every condition in docs/experiments_2d.md, 20 seeds, G = 100, n = 1,000) into
# results_final/<experiment>/<condition>, figures into figures_final/<experiment>.
#
# Usage (from the repository root, in the environment of requirements-final.txt):
#   conda activate mlr-final
#   mkdir -p logs/results_final && nohup bash scripts/run_all.sh > logs/results_final/run_all.log 2>&1 &
# Environment variables (all optional): PYTHON (default python), SEEDS (default "0 ... 19"), G (default 100),
#   OUT (default results_final), FIG (default figures_final), PARALLEL (default 4),
#   JOBS_ONLY=1 (write the job file and stop), SKIP_RUNS=1 (only links, checks, figures and tables).
#
# Determinism: every BLAS / OpenMP library runs single-threaded, parallelism comes only from PARALLEL separate
# processes (xargs -P), and the Mac is kept awake with caffeinate -i while the script runs.
#
# Shared baselines: no prevention, fresh real data, and 10% and 25% fresh real injection are run once, in
# OUT/baselines, with the union of the measurement settings of the experiments that use them (Wasserstein-2 every
# generation as in Experiments 1 and 3, quality metrics every 5 generations as in Experiments 4-6). Neither measurement
# draws random numbers, so the shares are the same as with each experiment's own settings. Each experiment folder links
# to them (relative symlinks), as do Experiment 5's quality_self_keep0.5 (-> Experiment 4) and Experiment 3's x0, x10
# and x25 (-> no prevention, 10% and 25% injection; real_data_injection(0) is exactly no prevention).
# OUT/checks holds runs with trivial settings (keep = 1, frac = 0), which scripts/final_checks.py compares with no
# prevention byte for byte.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19"}
G=${G:-100}
OUT=${OUT:-results_final}
FIG=${FIG:-figures_final}
PARALLEL=${PARALLEL:-4}
LOGS=logs/$(basename "$OUT")
JOBS=$LOGS/jobs.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export POT_BACKEND_DISABLE_TENSORFLOW=1
mkdir -p "$LOGS" "$OUT"

# --- 0. The environment must match requirements-final.txt (and Python 3.11) -------------------------------------
"$PYTHON" - <<'EOF'
import sys
from importlib.metadata import version
pins = [line.split("==") for line in open("requirements-final.txt") if "==" in line and not line.startswith("#")]
bad = [(p, v.strip(), version(p)) for p, v in pins if version(p) != v.strip()]
if sys.version_info[:2] != (3, 11) or bad:
    sys.exit(f"environment does not match requirements-final.txt: Python {sys.version.split()[0]}, {bad}")
print(f"environment OK: Python {sys.version.split()[0]}, " + ", ".join(f"{p} {v.strip()}" for p, v in pins))
EOF

# --- 1. Job file: one line per condition and group of 5 seeds ------------------------------------------------------
GROUPS_=()
read -ra S <<< "$SEEDS"
for ((i = 0; i < ${#S[@]}; i += 5)); do GROUPS_+=("${S[*]:i:5}"); done

# job <experiment folder, "" for OUT itself> <condition> <script and flags>; the slowest conditions come first.
: > "$JOBS"
job() {
    local dir=$1 name=$2; shift 2
    for g in "${GROUPS_[@]}"; do
        local tag
        tag=$(echo "$g" | awk '{print $1"-"$NF}')
        echo "$PYTHON $* --generations $G --seeds $g --out $OUT/${dir:+$dir/}$name > $LOGS/${dir:+${dir}_}${name}_seeds$tag.log 2>&1" >> "$JOBS"
    done
}
RS="scripts/run_strategies.py"
W5="--w2-every 5"
Q5="--w2-every 5 --quality-every 5"
ALL="--w2-every 1 --quality-every 5"   # shared baselines and Experiment 3

# Experiment 5: peer verifiers (slowest)
job exp5_verification verification_peer_k3_all_q0.05 $RS --strategy verification --verifier peer --k 3 --rule all --q 0.05 $Q5
job exp5_verification verification_peer_k3_majority_q0.05 $RS --strategy verification --verifier peer --k 3 --rule majority --q 0.05 $Q5
# Shared baselines
job baselines no_prevention $RS --strategy no_prevention $ALL
job baselines fresh_real $RS --strategy fresh_real $ALL
job baselines real_data_injection0.1 $RS --strategy real_data_injection --frac 0.1 $ALL
job baselines real_data_injection0.25 $RS --strategy real_data_injection --frac 0.25 $ALL
# Experiment 3: real data injection x = 0.05 and 1.0 (0, 0.10 and 0.25 are shared baselines)
job real_data_injection x5 $RS --strategy real_data_injection --frac 0.05 $ALL
job real_data_injection x100 $RS --strategy real_data_injection --frac 1.0 $ALL
# Experiment 2: provenance filtering
job exp2_provenance provenance_trained $RS --strategy provenance --detector trained $W5
for acc in 0.5 0.8 0.95 1; do
    job exp2_provenance provenance_symmetric_acc$acc $RS --strategy provenance --detector symmetric --acc $acc $W5
done
job exp2_provenance provenance_biased_acc0.95 $RS --strategy provenance --detector biased --acc 0.95 $W5
job exp2_provenance real_data_injection0.95 $RS --strategy real_data_injection --frac 0.95 $W5
# Experiment 1: rarest cluster 0.5% (the main run is the shared no-prevention baseline)
job "" no_prevention_rarest0.005 scripts/run_no_prevention.py --rarest-weight 0.005
# Experiment 4: quality filtering
for keep in 0.9 0.75 0.5 0.25; do
    job exp4_quality quality_self_keep$keep $RS --strategy quality --scorer self --keep $keep $Q5
done
for keep in 0.75 0.5; do
    job exp4_quality quality_reference_keep$keep $RS --strategy quality --scorer reference --keep $keep $Q5
done
job exp4_quality quality_self_keep0.5_real0.1 $RS --strategy quality --scorer self --keep 0.5 --real-frac 0.1 $Q5
# Experiment 5: fixed verifiers
for rule in all majority any; do
    job exp5_verification verification_fixed_k3_${rule}_q0.05 $RS --strategy verification --verifier fixed --k 3 --rule $rule --q 0.05 $Q5
done
job exp5_verification verification_fixed_k5_majority_q0.05 $RS --strategy verification --verifier fixed --k 5 --rule majority --q 0.05 $Q5
job exp5_verification verification_fixed_k3_majority_q0.2 $RS --strategy verification --verifier fixed --k 3 --rule majority --q 0.2 $Q5
job exp5_verification verification_fixed_k3_majority_q0.05_real0.1 $RS --strategy verification --verifier fixed --k 3 --rule majority --q 0.05 --frac 0.1 $Q5
# Experiment 6: retrieval anchoring
job exp6_retrieval retrieval_uniform_m500_frac0.25_s0.5 $RS --strategy retrieval --mode uniform --m 500 --frac 0.25 --s 0.5 $Q5
job exp6_retrieval retrieval_uniform_m500_frac0.1_s0.5 $RS --strategy retrieval --mode uniform --m 500 --frac 0.10 --s 0.5 $Q5
job exp6_retrieval retrieval_uniform_m100_frac0.25_s0.5 $RS --strategy retrieval --mode uniform --m 100 --frac 0.25 --s 0.5 $Q5
job exp6_retrieval retrieval_uniform_m500_frac0.25_s0 $RS --strategy retrieval --mode uniform --m 500 --frac 0.25 --s 0 $Q5
job exp6_retrieval retrieval_uniform_m1000_frac0.25_s0 $RS --strategy retrieval --mode uniform --m 1000 --frac 0.25 --s 0 $Q5
job exp6_retrieval retrieval_query_m500_frac1_alpha0.5_s0.5 $RS --strategy retrieval --mode query --m 500 --frac 1.0 --alpha 0.5 --s 0.5 $Q5
job exp6_retrieval retrieval_query_m500_frac1_alpha1_s0.5 $RS --strategy retrieval --mode query --m 500 --frac 1.0 --alpha 1.0 --s 0.5 $Q5
job exp6_retrieval retrieval_query_m500_frac0.25_alpha0.5_s0.5 $RS --strategy retrieval --mode query --m 500 --frac 0.25 --alpha 0.5 --s 0.5 $Q5
job exp6_retrieval real_reuse_injection0.25 $RS --strategy real_reuse_injection --frac 0.25 $Q5
job exp6_retrieval real_reuse_injection0.25_bank500 $RS --strategy real_reuse_injection --frac 0.25 --reuse-pool bank --m 500 $Q5
# Checks: trivial settings must equal no prevention (seeds 0 and 1, same measurement settings as the baseline)
CHECK_SEEDS=$(echo "$SEEDS" | awk '{print $1, $2}')
for name_flags in "quality_self_keep1|--strategy quality --scorer self --keep 1" \
                  "real_data_injection0|--strategy real_data_injection --frac 0" \
                  "retrieval_uniform_m500_frac0_s0.5|--strategy retrieval --mode uniform --m 500 --frac 0 --s 0.5"; do
    name=${name_flags%%|*}
    echo "$PYTHON $RS ${name_flags#*|} $ALL --generations $G --seeds $CHECK_SEEDS --out $OUT/checks/$name > $LOGS/checks_$name.log 2>&1" >> "$JOBS"
done
echo "job file $JOBS: $(wc -l < "$JOBS") jobs"
[ "${JOBS_ONLY:-0}" = 1 ] && exit 0

# --- 2. Run (PARALLEL processes, Mac kept awake while this script runs) --------------------------------------------
caffeinate -i -w $$ &
if [ "${SKIP_RUNS:-0}" != 1 ]; then
    start=$(date +%s)
    tr '\n' '\0' < "$JOBS" | xargs -0 -P "$PARALLEL" -n 1 sh -c || echo "WARNING: some jobs failed, see $LOGS"
    echo "runs finished in $(( $(date +%s) - start )) s"
fi

# --- 3. Links to the shared baselines ------------------------------------------------------------------------------
link() { mkdir -p "$(dirname "$OUT/$2")"; ln -sfn "$1" "$OUT/$2"; }
link baselines/no_prevention no_prevention
for d in exp2_provenance exp4_quality exp5_verification exp6_retrieval; do
    link ../baselines/no_prevention $d/no_prevention
    link ../baselines/fresh_real $d/fresh_real
done
link ../baselines/real_data_injection0.1 exp4_quality/real_data_injection0.1
link ../baselines/real_data_injection0.1 exp5_verification/real_data_injection0.1
link ../exp4_quality/quality_self_keep0.5 exp5_verification/quality_self_keep0.5
link ../baselines/real_data_injection0.25 exp6_retrieval/real_data_injection0.25
link ../baselines/no_prevention real_data_injection/x0
link ../baselines/real_data_injection0.1 real_data_injection/x10
link ../baselines/real_data_injection0.25 real_data_injection/x25

# --- 4. Checks, figures and tables --------------------------------------------------------------------------------
"$PYTHON" scripts/final_checks.py --out "$OUT" | tee "$OUT/checks/check_result.txt" || echo "WARNING: trivial-setting check failed"
"$PYTHON" scripts/plot_no_prevention.py --results "$OUT/no_prevention" --figures "$FIG/no_prevention"
"$PYTHON" scripts/plot_no_prevention.py --results "$OUT/no_prevention_rarest0.005" --figures "$FIG/no_prevention_rarest0.005"
"$PYTHON" scripts/plot_real_data_injection.py --results "$OUT/real_data_injection" --figures "$FIG/real_data_injection"
for e in exp2 exp4 exp5 exp6; do
    "$PYTHON" scripts/plot_strategies.py --experiment $e --root "$OUT" --figures-root "$FIG"
done
DOC=${DOC:-$([ "$OUT" = results_final ] && echo docs/final_vs_previous.md || echo "$OUT/final_vs_previous.md")}
"$PYTHON" scripts/compare_final.py --new "$OUT" --old archive/results_2d_previous --out "$DOC"
echo "done: results in $OUT, figures in $FIG, comparison in $DOC"
