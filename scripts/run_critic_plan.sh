#!/usr/bin/env bash
# The plan for the critic surrogate, start to end, unattended:
#   stage 1  freeze the policy of FIRST_POLICY, label new bodies with it (the return it
#            collects on each), and fit the critic on those labels
#   stage 2  train policies that see more bodies (scripts/run_critic_rotation.sh), then
#            label and fit again with each of them
#   stage 3  labels after a short training on the body instead of before it
#            ("potential"), measured for a sample of bodies, and a critic for them
# The critic is always tested on REFERENCE/labels, bodies that no policy and no critic
# trains on. Each stage skips what is already on disk, so the script can be started
# again after an interruption. A failed stage does not stop the later ones.
# Results are appended to PLAN/SUMMARY.md as they arrive.
#
#   bash scripts/run_critic_plan.sh            all of STAGES
#   bash scripts/run_critic_plan.sh --stage N  one stage
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export BASE=${BASE:-$ROOT/metamorph/output}
export REFERENCE=${REFERENCE:-$BASE/critic40}
export DATA_TAR=${DATA_TAR:-$ROOT/data_codesign.tar}
export SEED=${SEED:-3429}
export DEVICE=${DEVICE:-cuda:0}
export BATCH_ENVS=${BATCH_ENVS:-60}
export POOL_PER_CLUSTER=${POOL_PER_CLUSTER:-32}
export JITTER=${JITTER:-0.15}
export TRAIN_OPTS=${TRAIN_OPTS:-}  # extra config overrides; only for testing this script
PLAN=${PLAN:-$BASE/critic_plan}
STAGES=${STAGES:-"1 2 3"}
FIRST_POLICY=${FIRST_POLICY:-$BASE/critic320}     # run directory of an existing policy
LABEL_PER_CLUSTER=${LABEL_PER_CLUSTER:-200}        # bodies labelled per cluster
VARIANT_PER_CLUSTER=${VARIANT_PER_CLUSTER:-25}     # of those, bodies that also get scaled variants
VARIANTS=${VARIANTS:-2}
TEST_VARIANT_PER_CLUSTER=${TEST_VARIANT_PER_CLUSTER:-5}
TEST_VARIANTS=${TEST_VARIANTS:-4}
SIZES=${SIZES:-"500 1000 2000 4000"}
ENSEMBLE=${ENSEMBLE:-5}
ROTATION_ARMS=${ROTATION_ARMS:-"rot+rot_jit"}
ADAPT_PER_CLUSTER=${ADAPT_PER_CLUSTER:-2}          # bodies of each cluster in one training batch
ADAPT_TRAIN_BATCHES=${ADAPT_TRAIN_BATCHES:-6}
ADAPT_TEST_BATCHES=${ADAPT_TEST_BATCHES:-2}
ADAPT_STEPS=${ADAPT_STEPS:-1228800}                # 15 iterations of 32 x 2560 steps
ADAPT_PARALLEL=${ADAPT_PARALLEL:-2}
TEST=$REFERENCE/labels
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
mkdir -p "$PLAN"

stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
note() { printf '%s\n' "$*" >> "$PLAN/SUMMARY.md"; }
field() { "$LOKI_PYTHON" -c "import json, sys; value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]: value = value[int(key) if key.isdigit() else key]
print(value)" "$@"; }
latest_snapshot() { find "$1/seed_$SEED/snapshots" -name 'iter_*.pt' | sort | tail -n 1; }
rollout() {  # snapshot, config, selection, walker dir, output stem, replicates, [save observations: yes]
    local snapshot=$1 config=$2 selection=$3 walkers=$4 stem=$5 replicates=$6 keep=${7:-yes} extra=()
    [[ -f $stem.done ]] && return 0
    [[ $keep == yes ]] && extra=(--save-obs "$stem.npz")
    mkdir -p "$(dirname "$stem")"
    flock "$BASE/.critic_scoring.lock" "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$snapshot" \
        --config "$config" --selection "$selection" --walker-dir "$walkers" --out "$stem.jsonl" \
        --replicates "$replicates" --batch-envs "$BATCH_ENVS" --device "$DEVICE" "${extra[@]}" > "$stem.log" 2>&1
    touch "$stem.done"
}

clusters=$(field "$TEST/selection.json" n_clusters)
pool=$BASE/critic_pool$((clusters * POOL_PER_CLUSTER))

body_sets() {  # the bodies every policy is labelled on
    if [[ ! -f $pool/selection.json ]]; then
        # The rotation pool is chosen first so that the labelled bodies can avoid it.
        stage "choosing the rotation pool: $POOL_PER_CLUSTER bodies per cluster -> $pool"
        mkdir -p "$pool"
        [[ -e $pool/clustering ]] || ln -s "$REFERENCE/clustering" "$pool/clustering"
        "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$pool/clustering" --data-tar "$DATA_TAR" \
            --out-dir "$pool" --per-cluster "$POOL_PER_CLUSTER" --heldout-per-cluster 0 --spread \
            --exclude-selection "$TEST/selection.json"
    fi
    if [[ ! -f $PLAN/bodies/selection.json ]]; then
        stage "choosing $LABEL_PER_CLUSTER bodies per cluster to label -> $PLAN/bodies"
        mkdir -p "$PLAN/bodies"
        [[ -e $PLAN/bodies/clustering ]] || ln -s "$REFERENCE/clustering" "$PLAN/bodies/clustering"
        exclude=(--exclude-selection "$TEST/selection.json" --exclude-selection "$pool/selection.json")
        [[ -f $FIRST_POLICY/selection.json ]] && exclude+=(--exclude-selection "$FIRST_POLICY/selection.json")
        "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$PLAN/bodies/clustering" --data-tar "$DATA_TAR" \
            --out-dir "$PLAN/bodies" --per-cluster 0 --heldout-per-cluster "$LABEL_PER_CLUSTER" --seed 2 \
            --name-prefix b --allow-short "${exclude[@]}"
    fi
    if [[ ! -f $PLAN/bodies_variants/selection.json ]]; then
        stage "scaled variants of labelled bodies -> $PLAN/bodies_variants"
        "$LOKI_PYTHON" reproduction/critic_sets.py variants --selection "$PLAN/bodies/selection.json" \
            --walker-dir "$PLAN/bodies/eval_walkers" --out-dir "$PLAN/bodies_variants" \
            --per-cluster "$VARIANT_PER_CLUSTER" --variants "$VARIANTS" --scale "$JITTER"
    fi
    if [[ ! -f $PLAN/test_variants/selection.json ]]; then
        stage "scaled variants of test bodies -> $PLAN/test_variants"
        "$LOKI_PYTHON" reproduction/critic_sets.py variants --selection "$TEST/selection.json" \
            --walker-dir "$TEST/eval_walkers" --out-dir "$PLAN/test_variants" --per-cluster "$TEST_VARIANT_PER_CLUSTER" \
            --variants "$TEST_VARIANTS" --scale "$JITTER" --seed 1 --include-base
    fi
}

label_and_fit() {  # name, snapshot, config of the policy's run
    local name=$1 snapshot=$2 config=$3 out=$PLAN/policies/$1
    mkdir -p "$out"
    if [[ ! -f $out/fit/report.json ]]; then
        stage "$name: labelling bodies with $snapshot"
        rollout "$snapshot" "$config" "$PLAN/bodies/selection.json" "$PLAN/bodies/eval_walkers" "$out/train" 1
        rollout "$snapshot" "$config" "$PLAN/bodies_variants/selection.json" "$PLAN/bodies_variants/eval_walkers" "$out/train_variants" 1
        rollout "$snapshot" "$config" "$TEST/selection.json" "$TEST/eval_walkers" "$out/test" 2
        rollout "$snapshot" "$config" "$PLAN/test_variants/selection.json" "$PLAN/test_variants/eval_walkers" "$out/test_variants" 4
        stage "$name: fitting the critic"
        # shellcheck disable=SC2086
        "$LOKI_PYTHON" reproduction/critic_fit.py --snapshot "$snapshot" \
            --train "$out/train.jsonl" "$out/train.npz" --train "$out/train_variants.jsonl" "$out/train_variants.npz" \
            --test "$out/test.jsonl" "$out/test.npz" --variants "$out/test_variants.jsonl" "$out/test_variants.npz" \
            --clustering "$REFERENCE/clustering" --selection "$PLAN/bodies/selection.json" --selection "$TEST/selection.json" \
            --sizes $SIZES --ensemble "$ENSEMBLE" --device "$DEVICE" --out "$out/fit" 2> "$out/fit.err" | tee "$out/fit.log"
    fi
    printf '%s\n' "$snapshot" > "$out/snapshot"
    printf '%s\n' "$config" > "$out/config"
    note ""
    note "## Critic fitted on new bodies, policy: $name"
    note "Policy snapshot: $snapshot"
    note '```'
    cat "$out/fit.log" >> "$PLAN/SUMMARY.md"
    note '```'
}

stage1() {
    body_sets
    label_and_fit "$(basename "$FIRST_POLICY")_fixed" "$(latest_snapshot "$FIRST_POLICY")" "$FIRST_POLICY/seed_$SEED/config.yaml"
}

stage2() {
    body_sets
    stage "training the policies that see more bodies: $ROTATION_ARMS"
    ARMS=$ROTATION_ARMS bash scripts/run_critic_rotation.sh > "$PLAN/rotation.log" 2>&1
    note ""
    note "## Policies trained with rotation, PPO's own critic at every checkpoint"
    note '```'
    sed -n '/summary so far/,$p' "$PLAN/rotation.log" | grep -v '^\[' >> "$PLAN/SUMMARY.md" || true
    note '```'
    best_return=-1e9
    for arm in ${ROTATION_ARMS//+/ }; do
        run=$BASE/critic$((clusters * ${ACTIVE:-8}))_$arm
        # The checkpoint whose policy does best on half of the test bodies.
        read -r iteration reward < <("$LOKI_PYTHON" -c "import json, sys
table = json.load(open(sys.argv[1]))['runs'][sys.argv[2]]['checkpoints']
best = max(table, key=lambda i: table[i]['validation']['mean_return'])
print(best, table[best]['validation']['mean_return'])" "$BASE/critic_rotation_summary.json" "$arm")
        snapshot=$(printf '%s/seed_%s/snapshots/iter_%06d.pt' "$run" "$SEED" "$iteration")
        label_and_fit "$(basename "$run")" "$snapshot" "$run/seed_$SEED/config.yaml"
        if "$LOKI_PYTHON" -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$reward" "$best_return"; then
            best_return=$reward
            basename "$run" > "$PLAN/best_policy"
        fi
    done
}

stage3() {
    body_sets
    local name out snapshot config batch pids=() failed=0
    name=$(cat "$PLAN/best_policy" 2> /dev/null || echo "$(basename "$FIRST_POLICY")_fixed")
    [[ -f $PLAN/policies/$name/fit/critic.pt ]] || { echo "no fitted critic for $name; run stage 1 or 2 first" >&2; exit 1; }
    snapshot=$(cat "$PLAN/policies/$name/snapshot")
    config=$(cat "$PLAN/policies/$name/config")
    out=$PLAN/adapt/$name
    if [[ ! -d $out/train_0 ]]; then
        "$LOKI_PYTHON" reproduction/critic_sets.py batches --selection "$PLAN/bodies/selection.json" \
            --walker-dir "$PLAN/bodies/eval_walkers" --out-dir "$out" --per-cluster "$ADAPT_PER_CLUSTER" \
            --batches "$ADAPT_TRAIN_BATCHES" --prefix train
        "$LOKI_PYTHON" reproduction/critic_sets.py batches --selection "$TEST/selection.json" \
            --walker-dir "$TEST/eval_walkers" --out-dir "$out" --per-cluster "$ADAPT_PER_CLUSTER" \
            --batches "$ADAPT_TEST_BATCHES" --prefix test
    fi
    adapt() {  # train the policy on one batch of bodies, then measure what it now collects on each
        local batch=$1 walkers
        mkdir -p "$batch/logs"
        if [[ ! -f $batch/adapted.done ]]; then
            # shellcheck disable=SC2086
            bash scripts/train_critic40.sh --run-dir "$batch" --seed "$SEED" --steps "$ADAPT_STEPS" --device "$DEVICE" \
                CRITIC.INIT_SNAPSHOT "$snapshot" LOG_PERIOD 5 $TRAIN_OPTS >> "$batch/logs/train.log" 2>&1
            walkers=$(field "$batch/selection.json" source_walker_dir)
            rollout "$(latest_snapshot "$batch")" "$batch/seed_$SEED/config.yaml" "$batch/selection.json" "$walkers" \
                "$batch/adapted" 2 no
        fi
    }
    stage "$name: short training on batches of bodies ($ADAPT_STEPS steps each), then their returns"
    for batch in "$out"/train_* "$out"/test_*; do
        adapt "$batch" &
        pids+=($!)
        if ((${#pids[@]} == ADAPT_PARALLEL)); then
            for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
            pids=()
        fi
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed == 0)) || echo "a batch failed; continuing with the finished ones (see $out/*/logs)" >&2
    stage "$name: fitting the critic to the returns after training"
    targets=() test_targets=()
    for batch in "$out"/train_*; do [[ -f $batch/adapted.done ]] && targets+=(--target "$batch/adapted.jsonl"); done
    for batch in "$out"/test_*; do [[ -f $batch/adapted.done ]] && test_targets+=(--test-target "$batch/adapted.jsonl"); done
    ((${#targets[@]} && ${#test_targets[@]})) || { echo "no batch finished" >&2; exit 1; }
    "$LOKI_PYTHON" reproduction/critic_fit.py --snapshot "$snapshot" \
        --train "$PLAN/policies/$name/train.jsonl" "$PLAN/policies/$name/train.npz" \
        --test "$PLAN/policies/$name/test.jsonl" "$PLAN/policies/$name/test.npz" \
        "${targets[@]}" "${test_targets[@]}" --init-critic "$PLAN/policies/$name/fit/critic.pt" \
        --clustering "$REFERENCE/clustering" --selection "$PLAN/bodies/selection.json" --selection "$TEST/selection.json" \
        --ensemble "$ENSEMBLE" --device "$DEVICE" --out "$out/fit" 2> "$out/fit.err" | tee "$out/fit.log"
    note ""
    note "## Returns after a short training on the body (policy: $name)"
    note "Rank agreement between a body's return before and after the short training (test bodies): $(field "$out/fit/report.json" test own_return_vs_target)"
    note '```'
    cat "$out/fit.log" >> "$PLAN/SUMMARY.md"
    note '```'
}

if [[ ${1:-} == --stage ]]; then
    "stage${2:?}"
    exit 0
fi
note "# Critic surrogate plan, started $(date '+%F %T')"
for number in $STAGES; do
    stage "stage $number"
    if bash "$ROOT/scripts/run_critic_plan.sh" --stage "$number"; then
        note ""
        note "Stage $number finished $(date '+%F %T')."
    else
        note ""
        note "Stage $number FAILED $(date '+%F %T'); see the log of this script."
        echo "stage $number failed" >&2
    fi
done
note ""
note "All stages attempted, $(date '+%F %T')."
stage "done"
