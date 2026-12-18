#!/usr/bin/env bash
# Does the critic generalise better when it trains on more bodies per cluster?
# For each requested number of bodies per cluster: choose bodies (the body nearest
# to the cluster centre plus random members, never a body of the common test set),
# train one policy and critic, and score the critic on the common test set at the
# listed checkpoints and at the end. The common test set is REFERENCE/labels, the
# bodies already labelled by scripts/run_surrogate_labels.sh.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=${BASE:-$ROOT/metamorph/output}
REFERENCE=${REFERENCE:-$BASE/critic40}
DATA_TAR=${DATA_TAR:-$ROOT/data_codesign.tar}
PER_CLUSTER_LIST=${PER_CLUSTER_LIST:-"2 8"}
SEED=${SEED:-3429}
STEPS=${STEPS:-1e7}
CHECKPOINTS=${CHECKPOINTS:-"50 70"}  # iterations (multiples of LOG_PERIOD) scored during training
REPLICATES=${REPLICATES:-2}
BATCH_ENVS=${BATCH_ENVS:-60}
DEVICE=${DEVICE:-cuda:0}
POLL=${POLL:-30}
TRAIN_OPTS=${TRAIN_OPTS:-}  # extra config overrides; only for testing this script
TEST=$REFERENCE/labels
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh

stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
field() { "$LOKI_PYTHON" -c "import json, sys; value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]: value = value[int(key) if key.isdigit() else key]
print(value)" "$@"; }
score() {  # run directory, config, policy file, tag
    local run=$1 config=$2 policy=$3 tag=$4
    mkdir -p "$run/common_test"
    "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$policy" --config "$config" \
        --selection "$TEST/selection.json" --walker-dir "$TEST/eval_walkers" \
        --out "$run/common_test/rows_$tag.jsonl" --replicates "$REPLICATES" --batch-envs "$BATCH_ENVS" \
        --device "$DEVICE" > "$run/common_test/rollout_$tag.log" 2>&1
    "$LOKI_PYTHON" reproduction/critic_eval.py analyze --rows "$run/common_test/rows_$tag.jsonl" \
        --out "$run/common_test/summary_$tag.json" > /dev/null
    printf '[%s] RESULT %s %s: critic vs simulation = %s (mean return %s)\n' "$(date '+%F %T')" \
        "$(basename "$run")" "$tag" \
        "$(field "$run/common_test/summary_$tag.json" summaries 0 heldout critic_vs_simulation)" \
        "$(field "$run/common_test/summary_$tag.json" summaries 0 heldout mean_return)"
}
score_checkpoint() {  # run directory, iteration, trainer pid
    local run=$1 iteration=$2 trainer=$3 tag
    tag=$(printf 'iter_%06d' "$iteration")
    # The periodic checkpoint of iteration N is complete once iteration N+1 has started.
    until grep -q "^!!  $((iteration + 1)) " "$run/logs/train_seed_$SEED.log" 2>/dev/null; do
        kill -0 "$trainer" 2>/dev/null || return 0
        sleep "$POLL"
    done
    mkdir -p "$run/common_test"
    cp "$run/seed_$SEED/Unimal-v0.pt" "$run/common_test/$tag.pt"
    score "$run" "$run/seed_$SEED/config.yaml" "$run/common_test/$tag.pt" "$tag"
}

clusters=$(field "$TEST/selection.json" n_clusters)
runs=()
for per in $PER_CLUSTER_LIST; do
    run=$BASE/critic$((clusters * per))
    mkdir -p "$run/logs"
    [[ -e $run/clustering ]] || ln -s "$REFERENCE/clustering" "$run/clustering"
    if [[ ! -f $run/selection.json ]]; then
        stage "choosing $per bodies per cluster -> $run"
        "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$run/clustering" --data-tar "$DATA_TAR" \
            --out-dir "$run" --per-cluster "$per" --heldout-per-cluster 0 --spread \
            --exclude-selection "$TEST/selection.json"
    fi
    runs+=("$run")
done

stage "training ${runs[*]} (seed $SEED, until $STEPS steps); scoring checkpoints $CHECKPOINTS"
trainers=()
watchers=()
for run in "${runs[@]}"; do
    # shellcheck disable=SC2086
    bash scripts/train_critic40.sh --run-dir "$run" --seed "$SEED" --steps "$STEPS" --device "$DEVICE" $TRAIN_OPTS \
        >> "$run/logs/train_seed_$SEED.log" 2>&1 &
    trainer=$!
    trainers+=("$trainer")
    for iteration in $CHECKPOINTS; do
        score_checkpoint "$run" "$iteration" "$trainer" &
        watchers+=($!)
    done
done
status=0
for pid in "${trainers[@]}"; do wait "$pid" || status=1; done
for pid in "${watchers[@]}"; do wait "$pid" || echo "a checkpoint could not be scored" >&2; done
((status == 0)) || { echo "training failed; see the logs under ${runs[*]}" >&2; exit 1; }

stage "scoring the final critics on the common test set"
for run in "${runs[@]}" "$REFERENCE"; do
    snapshot=$(ls "$run/seed_$SEED"/snapshots/iter_*.pt 2>/dev/null | sort | tail -n 1)
    [[ -n $snapshot ]] || { echo "no snapshot yet in $run; skipped"; continue; }
    score "$run" "$run/seed_$SEED/config.yaml" "$snapshot" "final_$(basename "$snapshot" .pt)"
done
stage "done"
