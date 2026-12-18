#!/usr/bin/env bash
# Label many unseen bodies with the current policies and test how well their
# return can be predicted from the latent z:
#   choose bodies -> roll out each seed's latest periodic checkpoint -> fit predictors.
# The training runs are not touched: their checkpoints are copied first.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUN=${RUN:-$ROOT/metamorph/output/critic40}
DATA_TAR=${DATA_TAR:-$ROOT/data_codesign.tar}
LABELS=${LABELS:-$RUN/labels}
PER_CLUSTER=${PER_CLUSTER:-50}
SEEDS=${SEEDS:-"3429 3430"}
REPLICATES=${REPLICATES:-2}
DEVICE=${DEVICE:-cuda:0}
mkdir -p "$LABELS"
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

stage "choosing $PER_CLUSTER unseen bodies per cluster"
if [[ ! -f $LABELS/selection.json ]]; then
    "$LOKI_PYTHON" reproduction/critic_bodies.py --clustering "$RUN/clustering" --data-tar "$DATA_TAR" \
        --out-dir "$LABELS" --per-cluster 0 --heldout-per-cluster "$PER_CLUSTER" --seed 1
fi

stage "rolling out the policies of seeds $SEEDS"
rows=()
for seed in $SEEDS; do
    if [[ ! -f $LABELS/policy_seed_$seed.pt ]]; then
        cp "$RUN/seed_$seed/Unimal-v0.pt" "$LABELS/policy_seed_$seed.pt"
        printf 'seed %s: copied at %s, training iterations started so far: %s\n' "$seed" "$(date '+%T')" \
            "$(grep -c '^!!' "$RUN/logs/train_seed_$seed.log")" | tee -a "$LABELS/policy_provenance.txt"
    fi
    rows+=(--rows "$LABELS/rows_seed_$seed.jsonl")
    if [[ ! -f $LABELS/rows_seed_$seed.done ]]; then
        ( "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$LABELS/policy_seed_$seed.pt" \
            --config "$RUN/seed_$seed/config.yaml" --selection "$LABELS/selection.json" \
            --walker-dir "$LABELS/eval_walkers" --out "$LABELS/rows_seed_$seed.jsonl" \
            --replicates "$REPLICATES" --device "$DEVICE" > "$LABELS/rollout_seed_$seed.log" 2>&1 \
          && touch "$LABELS/rows_seed_$seed.done" ) &
    fi
done
wait
for seed in $SEEDS; do
    [[ -f $LABELS/rows_seed_$seed.done ]] || { echo "rollout failed for seed $seed; see $LABELS/rollout_seed_$seed.log" >&2; exit 1; }
done

stage "fitting predictors of return from z"
OMP_NUM_THREADS=8 "$LOKI_PYTHON" reproduction/surrogate_fit.py --selection "$LABELS/selection.json" "${rows[@]}" \
    --out "$LABELS/surrogate_fit.json"
stage "done"
