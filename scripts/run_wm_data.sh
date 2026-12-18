#!/usr/bin/env bash
# Transitions of the generalist policy on many bodies, for a body-conditioned world model
# (reproduction/wm_data.py): prepare the body list once, then PARTS workers share the shards.
#   bash scripts/run_wm_data.sh [OUT]          (default metamorph/output/wm_data; rerun to resume)
# Environment: PARTS (4), BATCH (48), STEPS (200), DEVICE (cuda:0), POLICY (critic320_rot_jit)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
BASE=${BASE:-$PWD/metamorph/output}
OUT=${1:-$BASE/wm_data}
PARTS=${PARTS:-4} BATCH=${BATCH:-48} STEPS=${STEPS:-200} DEVICE=${DEVICE:-cuda:0}
POLICY=${POLICY:-critic320_rot_jit}
mkdir -p "$OUT"
if [[ ! -f $OUT/manifest.jsonl ]]; then
    "$LOKI_PYTHON" reproduction/wm_data.py prepare --base "$BASE" --out "$OUT" --policy "$POLICY" --device "$DEVICE" \
        > "$OUT/prepare.log" 2>&1 || { cat "$OUT/prepare.log"; exit 1; }
fi
grep -v -i warn "$OUT/prepare.log" | tail -n 12
pids=()
for ((i = 0; i < PARTS; i++)); do
    "$LOKI_PYTHON" reproduction/wm_data.py collect --out "$OUT" --part "$i" --parts "$PARTS" --batch "$BATCH" \
        --steps "$STEPS" --device "$DEVICE" >> "$OUT/collect_$i.log" 2>&1 &
    pids+=($!)
done
echo "$(date '+%F %T') started ${#pids[@]} workers; progress: grep shard $OUT/collect_*.log"
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
"$LOKI_PYTHON" reproduction/wm_data.py summary --out "$OUT" > "$OUT/summary.log" 2>&1 || true
echo "$(date '+%F %T') finished (a worker failed: $fail); $OUT/summary.json"
[[ $fail == 0 ]] && touch "$OUT/done"
