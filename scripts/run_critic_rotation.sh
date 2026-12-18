#!/usr/bin/env bash
# Does the critic generalise better when training shows it more bodies?
# Each arm trains one policy and critic and is scored on the common test set
# (REFERENCE/labels, bodies no arm trains on) at every checkpoint:
#   rot      ACTIVE bodies per cluster in use, on a window that moves SHIFT bodies
#            every PERIOD iterations over a pool of POOL_PER_CLUSTER per cluster
#   rot_jit  the same, and every reset loads a randomly scaled variant of the body
#            (limb length, density, joint range, motor gear within +-JITTER)
#   jit40    the fixed bodies of REFERENCE with the random scaling: few bodies plus
#            continuous randomisation, the recipe of Shape Your Body in this setting
# ARMS lists what to run: arms joined by "+" train at the same time, groups
# separated by spaces one after the other. The fixed-set baselines are the runs
# already on disk (REFERENCE and the output of scripts/run_critic_scaling.sh).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
BASE=${BASE:-$ROOT/metamorph/output}
REFERENCE=${REFERENCE:-$BASE/critic40}
DATA_TAR=${DATA_TAR:-$ROOT/data_codesign.tar}
ARMS=${ARMS:-"rot+rot_jit jit40"}
POOL_PER_CLUSTER=${POOL_PER_CLUSTER:-32}
ACTIVE=${ACTIVE:-8}
SHIFT=${SHIFT:-2}
PERIOD=${PERIOD:-10}
JITTER=${JITTER:-0.15}
SEED=${SEED:-3429}
STEPS=${STEPS:-1e7}
REPLICATES=${REPLICATES:-2}
BATCH_ENVS=${BATCH_ENVS:-60}
DEVICE=${DEVICE:-cuda:0}
POLL=${POLL:-30}
BASELINES=${BASELINES:-"fixed40=$REFERENCE fixed80=$BASE/critic80 fixed320=$BASE/critic320"}  # shown next to the arms in the summary
TRAIN_OPTS=${TRAIN_OPTS:-}  # extra config overrides; only for testing this script
TEST=$REFERENCE/labels
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh

stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
field() { "$LOKI_PYTHON" -c "import json, sys; value = json.load(open(sys.argv[1]))
for key in sys.argv[2:]: value = value[int(key) if key.isdigit() else key]
print(value)" "$@"; }
score() {  # run directory, snapshot, tag. One scoring job at a time: each uses BATCH_ENVS processes.
    local run=$1 snapshot=$2 tag=$3
    mkdir -p "$run/common_test"
    flock "$BASE/.critic_scoring.lock" "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$snapshot" \
        --config "$run/seed_$SEED/config.yaml" --selection "$TEST/selection.json" --walker-dir "$TEST/eval_walkers" \
        --out "$run/common_test/rows_$tag.jsonl" --replicates "$REPLICATES" --batch-envs "$BATCH_ENVS" \
        --device "$DEVICE" > "$run/common_test/rollout_$tag.log" 2>&1
    "$LOKI_PYTHON" reproduction/critic_eval.py analyze --rows "$run/common_test/rows_$tag.jsonl" \
        --out "$run/common_test/summary_$tag.json" > /dev/null
    printf '[%s] RESULT %s %s: critic vs simulation = %s (mean return %s, top 10%% by critic %s)\n' \
        "$(date '+%F %T')" "$(basename "$run")" "$tag" \
        "$(field "$run/common_test/summary_$tag.json" summaries 0 heldout critic_vs_simulation)" \
        "$(field "$run/common_test/summary_$tag.json" summaries 0 heldout mean_return)" \
        "$(field "$run/common_test/summary_$tag.json" summaries 0 heldout top_decile_by_critic)"
}
watch_snapshots() {  # run directory, trainer pid: score every snapshot as it appears
    local run=$1 trainer=$2 alive meta tag
    while :; do
        alive=0
        kill -0 "$trainer" 2>/dev/null && alive=1
        for meta in "$run/seed_$SEED"/snapshots/iter_*.json; do
            [[ -e $meta ]] || continue
            tag=$(basename "$meta" .json)
            [[ -f $run/common_test/summary_$tag.json || -f $run/common_test/failed_$tag ]] && continue
            score "$run" "${meta%.json}.pt" "$tag" || {
                touch "$run/common_test/failed_$tag"
                echo "could not score $tag of $run; see $run/common_test/rollout_$tag.log" >&2
            }
        done
        ((alive)) || break  # the scan above ran after the trainer had stopped
        sleep "$POLL"
    done
}
arm_options() {  # config overrides of an arm
    local rotation="CRITIC.ROTATE_PERIOD $PERIOD CRITIC.ROTATE_GROUPS $clusters CRITIC.ROTATE_ACTIVE $ACTIVE CRITIC.ROTATE_SHIFT $SHIFT"
    case "$1" in
        rot) echo "$rotation" ;;
        rot_jit) echo "$rotation CRITIC.ATTRIBUTE_JITTER $JITTER" ;;
        jit40) echo "CRITIC.ATTRIBUTE_JITTER $JITTER" ;;
        *) echo "unknown arm: $1" >&2; return 2 ;;
    esac
}
summary() {
    local runs=() item
    for item in $BASELINES "${finished[@]}"; do
        [[ -d ${item#*=}/common_test ]] && runs+=(--run "$item")
    done
    ((${#runs[@]})) || return 0
    "$LOKI_PYTHON" reproduction/critic_curve.py "${runs[@]}" --out "$BASE/critic_rotation_summary.json"
}

clusters=$(field "$TEST/selection.json" n_clusters)
pool=$BASE/critic_pool$((clusters * POOL_PER_CLUSTER))
finished=()
for group in $ARMS; do
    names=() runs=() trainers=() watchers=()
    for arm in ${group//+/ }; do
        case "$arm" in
            rot|rot_jit)
                if [[ ! -f $pool/selection.json ]]; then
                    stage "choosing $POOL_PER_CLUSTER bodies per cluster -> $pool"
                    mkdir -p "$pool"
                    [[ -e $pool/clustering ]] || ln -s "$REFERENCE/clustering" "$pool/clustering"
                    "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$pool/clustering" \
                        --data-tar "$DATA_TAR" --out-dir "$pool" --per-cluster "$POOL_PER_CLUSTER" \
                        --heldout-per-cluster 0 --spread --exclude-selection "$TEST/selection.json"
                fi
                bodies=$(find "$pool/walkers/xml" -name '*.xml' | wc -l)
                ((bodies == clusters * POOL_PER_CLUSTER)) || { echo "$pool holds $bodies bodies, expected $((clusters * POOL_PER_CLUSTER))" >&2; exit 1; }
                # Body names sort cluster by cluster, so each cluster is one block of the body list.
                source_dir=$pool
                run=$BASE/critic$((clusters * ACTIVE))_$arm
                ;;
            jit40)
                source_dir=$REFERENCE
                run=$BASE/critic$(find "$REFERENCE/walkers/xml" -name '*.xml' | wc -l)_jit
                ;;
            *) echo "unknown arm: $arm" >&2; exit 2 ;;
        esac
        mkdir -p "$run/logs"
        [[ -e $run/walkers ]] || ln -s "$source_dir/walkers" "$run/walkers"
        [[ -e $run/selection.json ]] || ln -s "$source_dir/selection.json" "$run/selection.json"
        if [[ $(arm_options "$arm") == *ATTRIBUTE_JITTER* && ! -f $run/jitter_checked ]]; then
            stage "$arm: checking that every body of $run/walkers loads with scaled attributes"
            (cd metamorph && "$LOKI_PYTHON" -m metamorph.utils.attribute_jitter "$run/walkers" "$JITTER")
            touch "$run/jitter_checked"
        fi
        names+=("$arm")
        runs+=("$run")
    done

    stage "training ${names[*]} (seed $SEED, until $STEPS steps); every checkpoint is scored on $TEST"
    for index in "${!runs[@]}"; do
        run=${runs[$index]}
        # shellcheck disable=SC2046,SC2086
        bash scripts/train_critic40.sh --run-dir "$run" --seed "$SEED" --steps "$STEPS" --device "$DEVICE" \
            $(arm_options "${names[$index]}") $TRAIN_OPTS >> "$run/logs/train_seed_$SEED.log" 2>&1 &
        trainers+=($!)
        watch_snapshots "$run" "$!" &
        watchers+=($!)
    done
    status=0
    for pid in "${trainers[@]}"; do wait "$pid" || status=1; done
    for pid in "${watchers[@]}"; do wait "$pid" || true; done
    ((status == 0)) || { echo "training failed; see the logs under ${runs[*]}" >&2; exit 1; }
    for index in "${!runs[@]}"; do finished+=("${names[$index]}=${runs[$index]}"); done
    stage "summary so far"
    summary
done
stage "done"
