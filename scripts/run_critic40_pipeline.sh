#!/usr/bin/env bash
# Unattended first pass of the critic experiment:
#   wait for clustering -> choose bodies -> smoke test -> train -> evaluate.
# Finished stages are skipped, so the script can be run again (for example with a
# larger STEPS to continue training and re-evaluate).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUN=${RUN:-$ROOT/metamorph/output/critic40}
DATA_TAR=${DATA_TAR:-$ROOT/data_codesign.tar}
CLUSTER_LOG=${CLUSTER_LOG:-$ROOT/metamorph/output/_claude/cluster.log}
STEPS=${STEPS:-1e7}
SEEDS=${SEEDS:-"3429 3430"}
DEVICE=${DEVICE:-cuda:0}
TRAIN_OPTS=${TRAIN_OPTS:-}  # extra config overrides; only for testing this script
SMOKE_OPTS="PPO.NUM_ENVS 4 PPO.TIMESTEPS 256 PPO.BATCH_SIZE 512 PPO.EPOCHS 2 PPO.MAX_STATE_ACTION_PAIRS 8192.0 LOG_PERIOD 1"
LOGS="$RUN/logs"
mkdir -p "$LOGS"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh

stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { printf 'pipeline: %s\n' "$*" >&2; exit 1; }
latest_snapshot() { ls "$1"/snapshots/iter_*.pt | sort | tail -n 1; }
evaluate() {  # training output directory, then extra rollout options
    local out=$1 snapshot stem
    shift
    snapshot=$(latest_snapshot "$out")
    stem=$(basename "$snapshot" .pt)
    "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$snapshot" \
        --config "$out/config.yaml" --selection "$RUN/selection.json" \
        --walker-dir "$RUN/eval_walkers" --out "$out/eval/rows_$stem.jsonl" --device "$DEVICE" "$@"
    "$LOKI_PYTHON" reproduction/critic_eval.py analyze --rows "$out/eval/rows_$stem.jsonl" \
        --out "$out/eval/summary_$stem.json"
}

stage "waiting for clustering ($CLUSTER_LOG)"
until grep -q '^EXIT=' "$CLUSTER_LOG" 2>/dev/null; do sleep 20; done
grep -q '^EXIT=0$' "$CLUSTER_LOG" || die "clustering failed; see $CLUSTER_LOG"

stage "choosing bodies"
if [[ ! -f $RUN/selection.json ]]; then
    "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$RUN/clustering" \
        --data-tar "$DATA_TAR" --out-dir "$RUN"
fi

stage "smoke test: two tiny training segments, resume, snapshot, evaluation"
if [[ ! -f $RUN/smoke_ok ]]; then
    rm -rf -- "$RUN/seed_1"  # scratch output of an earlier smoke test
    # shellcheck disable=SC2086
    bash scripts/train_critic40.sh --run-dir "$RUN" --seed 1 --steps 2048 --device "$DEVICE" $SMOKE_OPTS \
        > "$LOGS/smoke_train_a.log" 2>&1
    # shellcheck disable=SC2086
    bash scripts/train_critic40.sh --run-dir "$RUN" --seed 1 --steps 4096 --device "$DEVICE" $SMOKE_OPTS \
        > "$LOGS/smoke_train_b.log" 2>&1
    [[ -f $RUN/seed_1/snapshots/iter_000001.pt && -f $RUN/seed_1/snapshots/iter_000003.pt ]] \
        || die "smoke test: snapshots missing"
    grep -q 'Resuming PPO state after iteration 1' "$LOGS/smoke_train_b.log" \
        || die "smoke test: the second segment did not resume"
    evaluate "$RUN/seed_1" --replicates 2 --steps 50 > "$LOGS/smoke_eval.log" 2>&1
    touch "$RUN/smoke_ok"
fi

stage "training seeds $SEEDS until $STEPS steps each"
pids=()
for seed in $SEEDS; do
    # shellcheck disable=SC2086
    bash scripts/train_critic40.sh --run-dir "$RUN" --seed "$seed" --steps "$STEPS" --device "$DEVICE" $TRAIN_OPTS \
        >> "$LOGS/train_seed_$seed.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0)) || die "training failed; see $LOGS/train_seed_*.log"

stage "evaluating the critic on training and held-out bodies"
rows=()
for seed in $SEEDS; do
    evaluate "$RUN/seed_$seed" >> "$LOGS/eval_seed_$seed.log" 2>&1
    rows+=("$RUN/seed_$seed/eval/rows_$(basename "$(latest_snapshot "$RUN/seed_$seed")" .pt).jsonl")
done
if ((${#rows[@]} >= 2)); then
    "$LOKI_PYTHON" reproduction/critic_eval.py compare --first "${rows[0]}" --second "${rows[1]}" \
        > "$RUN/compare_seeds.json"
fi

stage "done"
for seed in $SEEDS; do
    printf '\n== seed %s ==\n' "$seed"
    cat "$RUN/seed_$seed"/eval/summary_*.json
done
[[ ! -f $RUN/compare_seeds.json ]] || { printf '\n== agreement between seeds ==\n'; cat "$RUN/compare_seeds.json"; }
