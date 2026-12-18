#!/usr/bin/env bash
# World model on a wm_data.py folder (reproduction/wm_train.py): wait until the data is complete, then
# train, evaluate (prediction error; H0 / H32 / H200 estimators against real returns), and the z-gradient
# test (decoded bodies simulated). Each finished stage leaves a .done file; rerun to resume.
#   bash scripts/run_wm.sh [FOLDER]        (default metamorph/output/wm_data)
# Environment: DEVICE (cuda:0); TRAIN_OPTS, EVAL_OPTS, ZTEST_OPTS (extra arguments of each stage)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
FOLDER=${1:-$PWD/metamorph/output/wm_data}
DEVICE=${DEVICE:-cuda:0}
mkdir -p "$FOLDER/wm"
stage() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
until [[ -f $FOLDER/done ]]; do sleep 120; done
for step in train evaluate ztest; do
    if [[ ! -f $FOLDER/wm/$step.done ]]; then
        stage "$step"
        opts=${TRAIN_OPTS:-}
        [[ $step == evaluate ]] && opts=${EVAL_OPTS:-}
        [[ $step == ztest ]] && opts=${ZTEST_OPTS:-}
        # shellcheck disable=SC2086
        "$LOKI_PYTHON" reproduction/wm_train.py "$step" --folder "$FOLDER" --device "$DEVICE" $opts \
            > "$FOLDER/wm/$step.out" 2>&1 || { stage "$step failed: $FOLDER/wm/$step.out"; exit 1; }
        touch "$FOLDER/wm/$step.done"
    fi
done
stage "finished: $FOLDER/wm/report.json, $FOLDER/wm/ztest/summary.json"
