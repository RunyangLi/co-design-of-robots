#!/usr/bin/env bash
# One-step response of the frozen policy on the bodies of the short-training stage (run_critic_plan.sh
# stage 3), and how well it predicts their return after that training.
#   bash scripts/run_response_probe.sh PLAN_DIR [POLICY_NAME]
# Environment: DEVICE (cuda:0), REPLICATES (8), BATCH_ENVS (40), SEED (11).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
PLAN=$(cd "$1" && pwd)
name=${2:-$(cat "$PLAN/best_policy")}
DEVICE=${DEVICE:-cuda:0} REPLICATES=${REPLICATES:-8} BATCH_ENVS=${BATCH_ENVS:-40} SEED=${SEED:-11}
adapt=$PLAN/adapt/$name
out=$PLAN/probe/$name
snapshot=$(cat "$PLAN/policies/$name/snapshot")
config=$(cat "$PLAN/policies/$name/config")
mkdir -p "$out"
probes=() after=()
for batch in "$adapt"/train_* "$adapt"/test_*; do
    [[ -f $batch/adapted.done ]] || continue
    group=$(basename "$batch")
    if [[ ! -f $out/$group.done ]]; then
        walkers=$("$LOKI_PYTHON" -c "import json, sys; print(json.load(open(sys.argv[1]))['source_walker_dir'])" "$batch/selection.json")
        "$LOKI_PYTHON" reproduction/response_probe.py rollout --snapshot "$snapshot" --config "$config" \
            --selection "$batch/selection.json" --walker-dir "$walkers" --out "$out/$group.npz" \
            --replicates "$REPLICATES" --batch-envs "$BATCH_ENVS" --device "$DEVICE" --seed "$SEED" \
            > "$out/$group.log" 2>&1
        touch "$out/$group.done"
    fi
    echo "$(date '+%F %T') $group probed"
    probes+=(--probe "$group" "$out/$group.npz")
    after+=(--after "$group" "$batch/adapted.jsonl")
done
"$LOKI_PYTHON" reproduction/response_probe.py analyze "${probes[@]}" "${after[@]}" --out "$out/report.json" > "$out/analyze.log" 2>&1
touch "$out/done"
echo "$(date '+%F %T') finished: $out/report.json"
