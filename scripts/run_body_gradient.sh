#!/usr/bin/env bash
# Step 0 of the alternating co-design plan: does the critic's gradient with respect to a body's
# attributes point to better bodies? For each pilot body, two policies: the one fine-tuned on that
# body (pilot, last snapshot) and the generalist it started from (trained with attribute jitter).
#   bash scripts/run_body_gradient.sh
# Environment: DEVICE (cuda:0), REPLICATES (8), SEED (0).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/activate_critic_env.sh
PLAN=metamorph/output/critic_plan; POL=critic320_rot_jit
PILOT=$PWD/metamorph/output/finetune_pilot
OUT=$PWD/metamorph/output/body_gradient
DEVICE=${DEVICE:-cuda:0} REPLICATES=${REPLICATES:-8} SEED=${SEED:-0}
GSNAP=$(readlink -f "$(cat $PLAN/policies/$POL/snapshot)")
GCONF=$(readlink -f "$(cat $PLAN/policies/$POL/config)")
mkdir -p "$OUT"
probe() {  # name policy-tag snapshot config
    local dir=$OUT/$1/$2
    [[ -f $dir/summary.json ]] && return 0
    mkdir -p "$dir"
    "$LOKI_PYTHON" reproduction/body_gradient.py probe --snapshot "$3" --config "$4" \
        --walker-dir "$PILOT/$1/walkers" --name "$1" --out "$dir" --replicates "$REPLICATES" \
        --device "$DEVICE" --seed "$SEED" > "$dir/log" 2>&1 || { echo "$1 $2 failed (see $dir/log)"; return 0; }
    echo "$(date '+%F %T') $1 $2 done"
}
for body in $(cat "$PILOT/bodies.txt" | sed 's/^bodies: //; s/ (.*//'); do
    fsnap=$(ls "$PILOT/$body"/seed_*/snapshots/iter_*.pt | sort | tail -1)
    fconf=$(ls "$PILOT/$body"/seed_*/config.yaml | head -1)
    echo "$body: fine-tuned $(basename "$fsnap"), jitter in its config: $(grep -A0 ATTRIBUTE_JITTER "$fconf" | tr -d ' ')"
    probe "$body" finetuned "$fsnap" "$fconf" &
    probe "$body" generalist "$GSNAP" "$GCONF" &
    wait
done
for f in "$OUT"/*/*/log; do grep -h -E "base return|step|^  0\." "$f" | sed "s|^|$(basename "$(dirname "$(dirname "$f")")")/$(basename "$(dirname "$f")"): |"; done > "$OUT/all.txt"
touch "$OUT/done"
echo "$(date '+%F %T') finished: $OUT/all.txt"
