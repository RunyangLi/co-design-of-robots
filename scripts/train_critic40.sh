#!/usr/bin/env bash
# Train one policy and critic on the bodies chosen by reproduction/critic_bodies.py.
# Plain MetaMorph PPO on a fixed body set (tools/train_critic.py): no pool evolution,
# no body is dropped. Hyperparameters follow scripts/train_epoch191_cluster.sh.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/train_critic40.sh --run-dir DIR [--seed N] [--steps N]
                                      [--device cuda:0] [--dry-run] [CFG OPTS...]

  --run-dir DIR  Directory written by critic_bodies.py (holds walkers/).
                 Output goes to DIR/seed_N.
  --seed N       Random seed; default 3429.
  --steps N      Stop once this many environment steps have run in total;
                 default 1e7. The learning-rate schedule always spans 1e8 steps,
                 so calling again with a larger value continues the same run.
  --dry-run      Print the command only.
  CFG OPTS       Extra "KEY VALUE" overrides appended last, e.g. for a smoke test.
EOF
}
fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }

RUN= SEED=3429 STEPS=1e7 DEVICE=cuda:0 DRY_RUN=0
EXTRA=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --run-dir) RUN=${2:?}; shift 2 ;;
        --seed) SEED=${2:?}; shift 2 ;;
        --steps) STEPS=${2:?}; shift 2 ;;
        --device) DEVICE=${2:?}; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --*) fail "unknown option: $1" ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done
[[ -n $RUN ]] || fail '--run-dir is required'
# The config key is a float: "1e7" and "10000000" both become "10000000.0".
STEPS=$(awk -v steps="$STEPS" 'BEGIN { printf "%.1f", steps }')
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
RUN="$(readlink -m -- "$RUN")"
WALKER_DIR="$RUN/walkers"
[[ -d $WALKER_DIR/xml ]] || fail "no walkers in $WALKER_DIR (run reproduction/critic_bodies.py first)"
# Fixed, sorted body order: os.listdir order would differ between machines.
WALKERS=$(cd "$WALKER_DIR/xml" && ls -- *.xml | sed 's/\.xml$//' | sort | sed "s/.*/'&'/" | paste -sd, -)
OUT="$RUN/seed_$SEED"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_critic_env.sh"

COMMAND=("$LOKI_PYTHON" tools/train_critic.py --resume-state auto --cfg configs/ft.yaml
    OUT_DIR "$OUT" LOKI.FINETUNE True ENV.WALKER_DIR "$WALKER_DIR" ENV.WALKERS "[$WALKERS]"
    PPO.MAX_STATE_ACTION_PAIRS 1e8 PPO.NUM_ENVS 32 PPO.TIMESTEPS 2560
    PPO.EPOCHS 8 PPO.BATCH_SIZE 5120
    PPO.EARLY_EXIT True PPO.EARLY_EXIT_STATE_ACTION_PAIRS "$STEPS"
    LOG_PERIOD 10 DEVICE "$DEVICE" ENV.TYPE ft RNG_SEED "$SEED" "${EXTRA[@]}")

printf 'Output: %s\nWorking directory: %s\nCommand:' "$OUT" "$ROOT/metamorph"
printf ' %q' "${COMMAND[@]}"
printf '\n'
((DRY_RUN)) && exit 0
cd -- "$ROOT/metamorph"
exec "${COMMAND[@]}"
