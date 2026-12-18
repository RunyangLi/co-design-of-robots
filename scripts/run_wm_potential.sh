#!/usr/bin/env bash
# Potential by imagined training (reproduction/wm_potential.py): the adapt batches (generalist trained
# with PPO on 80 bodies at once) and the pilot bodies (trained on one body), PARALLEL jobs at a time on
# the GPU, then the summary against the real training results.
#   bash scripts/run_wm_potential.sh [OUT]       (default metamorph/output/wm_data/potential_NAME)
# Environment: WM (wm_data folder), NAME (wm2), POLICY (critic320_rot_jit), PARALLEL (2), DEVICE (cuda:0),
#   OPTS (extra arguments of wm_potential.py run), PILOT_REAL (NAME=BEFORE:AFTER ... of the pilot runs)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
BASE=$PWD/metamorph/output
WM=${WM:-$BASE/wm_data}
NAME=${NAME:-wm2}
POLICY=${POLICY:-critic320_rot_jit}
OUT=${1:-$WM/potential_$NAME}
PARALLEL=${PARALLEL:-2}
DEVICE=${DEVICE:-cuda:0}
OPTS=${OPTS:-}
PILOT_REAL=${PILOT_REAL:-"h09_034=326:812 g029c022=465:722 g029c113=495:650 h31_023=339:591"}
mkdir -p "$OUT"
jobs=()
for batch in "$BASE/critic_plan/adapt/$POLICY"/train_* "$BASE/critic_plan/adapt/$POLICY"/test_*; do
    [[ -f $batch/adapted.jsonl ]] && jobs+=("--adapt $batch")
done
pilots=""
for item in $PILOT_REAL; do pilots+="${item%%=*} "; done
jobs+=("--pilot $pilots")
printf '[%s] %d jobs, %d at a time; log %s\n' "$(date '+%F %T')" "${#jobs[@]}" "$PARALLEL" "$OUT/run.log"
running=0
for job in "${jobs[@]}"; do
    # shellcheck disable=SC2086
    "$LOKI_PYTHON" reproduction/wm_potential.py run --folder "$WM" --name "$NAME" --out "$OUT" $job \
        --device "$DEVICE" $OPTS >> "$OUT/jobs.log" 2>&1 &
    running=$((running + 1))
    if ((running == PARALLEL)); then
        wait -n || echo "a job failed (see $OUT/jobs.log)"
        running=$((running - 1))
    fi
done
while ((running > 0)); do wait -n || echo "a job failed (see $OUT/jobs.log)"; running=$((running - 1)); done
# shellcheck disable=SC2086
"$LOKI_PYTHON" reproduction/wm_potential.py summary --out "$OUT" --pilot-real $PILOT_REAL > "$OUT/summary.log" 2>&1
printf '[%s] finished: %s\n' "$(date '+%F %T')" "$OUT/summary.json"
