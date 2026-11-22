#!/usr/bin/env bash
# Start one NEW cluster evolution experiment with the frozen epoch191 VAE.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/train_epoch191_cluster.sh [CLUSTER_INDEX] --cluster-tar-dir DIR [options]

Starts a new flat-terrain Loki experiment; CLUSTER_INDEX defaults to 0 (0..39).

Options:
  --cluster-tar-dir DIR  Required: tar directory from the NEW clustering run.
  --vae-path DIR   VAE directory containing model.pt; default:
                    <repo>/pretrained/vae_epoch191
  --device cuda:N  Logical GPU within CUDA_VISIBLE_DEVICES; default: cuda:0.
  --output-dir DIR  New, empty output directory. Default:
                    <repo>/metamorph/output/epoch191_server/clusterXX
  --seed N         Random seed in 0..4294967295; default: 3429.
  --dry-run        Print paths/environment/command without starting training,
                    importing Torch, or creating output files.
  -h, --help       Show this help.

Environment:
  LOKI_PYTHON              Python executable; default: python on the current PATH.
  CUDA_VISIBLE_DEVICES    Choose GPU(s) before invocation; this script preserves it.
  MUJOCO_PY_MUJOCO_PATH   MuJoCo 2.1 directory, configured for the new machine.
  LD_LIBRARY_PATH        MuJoCo/OSMesa library search paths for the new machine.

Required assets:
  <repo>/pretrained/vae_epoch191/model.pt
  <explicit --cluster-tar-dir>/latent_cluster40_<CLUSTER_INDEX>.tar

The script refuses non-empty output directories and the historical epoch191 run.
It runs in the foreground; it does not launch the old controller or other clusters.
For queued multi-GPU training and --resume-state auto, use:
  python -m reproduction.parallel_rl --help
Nominal budget: 100,000,000 steps; 1,220 updates x 32 envs x 2,560 steps
executes 99,942,400 training steps, matching the original cluster00 experiment.
EOF
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }

CLUSTER_INDEX=0
CLUSTER_GIVEN=0
OUTPUT_DIR=
SEED=3429
DRY_RUN=0
CLUSTER_DIR=
VAE_DIR=
DEVICE=cuda:0
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --cluster-tar-dir)
            (($# >= 2)) || fail '--cluster-tar-dir requires a directory'
            CLUSTER_DIR=$2; shift 2 ;;
        --vae-path)
            (($# >= 2)) || fail '--vae-path requires a directory'
            VAE_DIR=$2; shift 2 ;;
        --device)
            (($# >= 2)) || fail '--device requires cuda:N'
            DEVICE=$2; shift 2 ;;
        --output-dir)
            (($# >= 2)) || fail '--output-dir requires a directory'
            OUTPUT_DIR=$2; shift 2 ;;
        --seed)
            (($# >= 2)) || fail '--seed requires a non-negative integer'
            SEED=$2; shift 2 ;;
        --*) fail "unknown option: $1" ;;
        *)
            ((CLUSTER_GIVEN == 0)) || fail "unexpected argument: $1"
            CLUSTER_INDEX=$1; CLUSTER_GIVEN=1; shift ;;
    esac
done

[[ -n "$CLUSTER_DIR" ]] || fail '--cluster-tar-dir must explicitly select the NEW clustering tar directory'
[[ "$DEVICE" =~ ^cuda:[0-9]+$ ]] || fail '--device must be a logical device such as cuda:0'

[[ "$CLUSTER_INDEX" =~ ^[0-9]{1,2}$ ]] || fail 'CLUSTER_INDEX must be 0..39'
CLUSTER_INDEX=$((10#$CLUSTER_INDEX))
((CLUSTER_INDEX < 40)) || fail 'CLUSTER_INDEX must be 0..39'
[[ "$SEED" =~ ^[0-9]{1,10}$ ]] || fail '--seed must be an integer in 0..4294967295'
SEED=$((10#$SEED))
((SEED <= 4294967295)) || fail '--seed must be an integer in 0..4294967295'

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON=${LOKI_PYTHON:-python}
command -v "$PYTHON" >/dev/null 2>&1 || fail "Python executable not found: $PYTHON"
printf -v CLUSTER_NAME 'cluster%02d' "$CLUSTER_INDEX"
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT/metamorph/output/epoch191_server/$CLUSTER_NAME"}
# Standard-library-only path resolution also catches symlinks into the old run.
OUTPUT_DIR="$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$OUTPUT_DIR")"
case "$OUTPUT_DIR/" in
    "$ROOT/reproduction/runs/epoch191_20261113/"*)
        fail 'choose a new output directory outside the historical epoch191 run' ;;
esac
if [[ -e "$OUTPUT_DIR" ]]; then
    [[ -d "$OUTPUT_DIR" ]] || fail "output path is not a directory: $OUTPUT_DIR"
    [[ -z "$(ls -A -- "$OUTPUT_DIR")" ]] || fail "output directory is not empty: $OUTPUT_DIR"
fi

VAE_DIR=${VAE_DIR:-"$ROOT/pretrained/vae_epoch191"}
VAE_DIR="$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$VAE_DIR")"
CLUSTER_DIR="$("$PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$CLUSTER_DIR")"
CLUSTER_TAR="$CLUSTER_DIR/latent_cluster40_$CLUSTER_INDEX.tar"
MISSING=0
for ASSET in "$VAE_DIR/model.pt" "$CLUSTER_TAR"; do
    if [[ ! -s "$ASSET" ]]; then
        printf 'Missing asset: %s\n' "$ASSET" >&2
        MISSING=1
    fi
done
if ((MISSING && !DRY_RUN)); then
    fail 'download assets first: python scripts/download_migration_assets.py --extract'
fi

export PYTHONPATH="$ROOT:$ROOT/metamorph:$ROOT/derl${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_PY_FORCE_CPU=1
export WANDB_MODE=${WANDB_MODE:-disabled} WANDB_DISABLED=${WANDB_DISABLED:-true}
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

COMMAND=("$PYTHON" tools/train_loki.py
    --cfg configs/ft.yaml --vae_path "$VAE_DIR" --device "$DEVICE"
    OUT_DIR "$OUTPUT_DIR"
    LOKI.TRAIN True LOKI.NUM_WALKER 20 LOKI.NUM_DROP_WALKER 2
    LOKI.DROP_FREQ 2 LOKI.DROP_WARMUP 2 LOKI.SAMPLE_SIZE 128
    LOKI.MUTATE_SAMPLE False LOKI.NUM_CLUSTERS 40
    LOKI.CLUSTER_LABEL "$CLUSTER_INDEX" LOKI.CLUSTER_TAR_DIR "$CLUSTER_DIR"
    LOKI.RESUME_ITER -1 PPO.MAX_STATE_ACTION_PAIRS 1e8
    PPO.NUM_ENVS 32 PPO.TIMESTEPS 2560 PPO.EPOCHS 8 PPO.BATCH_SIZE 5120
    LOG_PERIOD 10 DEVICE "$DEVICE" ENV.TYPE ft RNG_SEED "$SEED")

printf 'Repository: %s\nOutput: %s\n' "$ROOT" "$OUTPUT_DIR"
printf 'CUDA_VISIBLE_DEVICES: %s\n' "${CUDA_VISIBLE_DEVICES-<unset; CUDA default visibility applies>}"
printf 'MUJOCO_PY_MUJOCO_PATH: %s\n' "${MUJOCO_PY_MUJOCO_PATH-<unset; mujoco-py default applies>}"
printf 'Working directory: %s\nCommand:' "$ROOT/metamorph"
printf ' %q' "${COMMAND[@]}"
printf '\n'
if ((DRY_RUN)); then
    printf 'Dry run only; no training started and no output directory created.\n'
    exit 0
fi

cd -- "$ROOT/metamorph"
exec "${COMMAND[@]}"
