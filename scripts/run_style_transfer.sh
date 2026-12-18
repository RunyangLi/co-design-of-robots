#!/usr/bin/env bash
# Morphology style transfer check (reproduction/style_transfer.py), end to end.
#   1 pick    source body, target clusters, encoding check   (no rollouts)
#   2 search  one process per pair, every lambda            (critic and VAE only)
#   3 verify  roll out the bodies found, the sources and the best existing
#             bodies of each target cluster with the same frozen policy
#   4 report  REPORT.md
# Restartable: finished steps are skipped. Usage, from anywhere:
#   VAE=<checkpoint> bash scripts/run_style_transfer.sh
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
source scripts/activate_critic_env.sh
BASE=${BASE:-$ROOT/metamorph/output}
REFERENCE=${REFERENCE:-$BASE/critic40}
PLAN=${PLAN:-$BASE/critic_plan}
OUT=${OUT:-$BASE/style_transfer}
VAE=${VAE:?set VAE to the checkpoint the clustering was made with}
POLICY=${POLICY:-$(cat "$PLAN/best_policy")}
N_TARGETS=${N_TARGETS:-3}
LAMBDAS=${LAMBDAS:-0,1,3,10}
GENERATIONS=${GENERATIONS:-15}
POPULATION=${POPULATION:-8}
CHILDREN=${CHILDREN:-16}
REPLICATES=${REPLICATES:-4}
DEVICE=${DEVICE:-cuda:0}
mkdir -p "$OUT"
note() { echo "[$(date '+%F %T')] $*"; }

if [[ ! -f $OUT/pairs.json ]]; then
    note "pick (policy $POLICY)"
    "$LOKI_PYTHON" reproduction/style_transfer.py pick --reference "$REFERENCE" --plan "$PLAN" \
        --policy "$POLICY" --vae "$VAE" --out "$OUT" --n-targets "$N_TARGETS" --device cpu \
        > "$OUT/pick.log" 2>&1 || { tail -20 "$OUT/pick.log"; exit 1; }
    grep -E "^encoding check|^source" "$OUT/pick.log"
fi

pairs=$("$LOKI_PYTHON" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['pairs']))" "$OUT/pairs.json")
pids=()
for ((i = 0; i < pairs; i++)); do
    note "search pair $i"
    "$LOKI_PYTHON" reproduction/style_transfer.py search --out "$OUT" --pair "$i" --lambdas "$LAMBDAS" \
        --generations "$GENERATIONS" --population "$POPULATION" --children "$CHILDREN" --device cpu \
        > "$OUT/search_$i.log" 2>&1 &
    pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { note "search pair $i failed"; tail -20 "$OUT/search_$i.log"; failed=1; }
done
[[ $failed == 0 ]] || exit 1
grep -h "^lambda" "$OUT"/search_*.log || true

if [[ ! -f $OUT/verify/rows.done ]]; then
    "$LOKI_PYTHON" reproduction/style_transfer.py verify --out "$OUT"
    snapshot=$(cat "$PLAN/policies/$POLICY/snapshot")
    config=$(cat "$PLAN/policies/$POLICY/config")
    note "rollout ($REPLICATES replicates)"
    "$LOKI_PYTHON" reproduction/critic_eval.py rollout --snapshot "$snapshot" --config "$config" \
        --selection "$OUT/verify/selection.json" --walker-dir "$OUT/verify/eval_walkers" \
        --out "$OUT/verify/rows.jsonl" --replicates "$REPLICATES" --device "$DEVICE" \
        > "$OUT/verify/rollout.log" 2>&1 || { tail -20 "$OUT/verify/rollout.log"; exit 1; }
    touch "$OUT/verify/rows.done"
fi
"$LOKI_PYTHON" reproduction/style_transfer.py report --out "$OUT"
note "done: $OUT/REPORT.md"
