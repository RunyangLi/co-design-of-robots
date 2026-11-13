#!/usr/bin/env bash
set -euo pipefail

# Runtime and paths for this server; original training values are below.
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /home/vivian/miniconda3/etc/profile.d/conda.sh
conda activate loki
cd "$REPO_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline

BATCH_SIZE=4096
H_DIM=32
D_DEPTH=32
WDS=1e-5
LR=1e-4
NUM_LAYER=4
NUM_HEAD=4
FACTOR=8
NUM_EPOCHS="${LOKI_VAE_NUM_EPOCHS:-500}"

DATA_PATH="$REPO_DIR/../webdataset_official_500k.tar"
RUN_NAME="${LOKI_VAE_RUN_NAME:-official_500k_cuda1_$(date -u +%Y%m%dT%H%M%SZ)}"
CKPT_DIR="$RUN_NAME"
LOG_PATH="$REPO_DIR/log/train_vae/$RUN_NAME"
mkdir -p "$LOG_PATH"
export WANDB_DIR="$LOG_PATH"

LOG_FILE="$LOG_PATH/train.log"
test -s "$DATA_PATH"
if [[ -e "$REPO_DIR/vae/checkpoints/$CKPT_DIR/model.pt" && -z "${LOKI_VAE_RESUME_CHECKPOINT:-}" ]]; then
    printf '%s\n' "Checkpoint already exists; refusing to overwrite: $CKPT_DIR" >&2
    exit 1
fi
TRAIN_EXTRA_ARGS=(--save_training_state --epoch_offset "${LOKI_VAE_EPOCH_OFFSET:-0}" \
    --step_record_dir "$REPO_DIR/vae/checkpoints/$CKPT_DIR/step_records" --min_free_gb 20)
if [[ -n "${LOKI_VAE_INIT_WEIGHTS:-}" ]]; then
    test -s "$LOKI_VAE_INIT_WEIGHTS"
    TRAIN_EXTRA_ARGS+=(--init_weights "$LOKI_VAE_INIT_WEIGHTS")
fi
if [[ -n "${LOKI_VAE_RESUME_CHECKPOINT:-}" ]]; then
    test -s "$LOKI_VAE_RESUME_CHECKPOINT"
    TRAIN_EXTRA_ARGS+=(--resume_checkpoint "$LOKI_VAE_RESUME_CHECKPOINT")
fi
if [[ -n "${LOKI_VAE_DATA_CACHE:-}" ]]; then
    test -s "$LOKI_VAE_DATA_CACHE/manifest.json"
    TRAIN_EXTRA_ARGS+=(--data_cache "$LOKI_VAE_DATA_CACHE")
fi
printf '%s\n' "Run: $RUN_NAME" "Dataset: $DATA_PATH" "Log: $LOG_FILE" \
    "Physical GPU: 1; logical GPU: 0; batch: $BATCH_SIZE; epochs: $NUM_EPOCHS"

# The service tracks this foreground sequence: training, then reconstruction.
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
python -u vae/train.py \
                        --gpu 0 \
                        --lr "$LR" \
                        --batch_size "$BATCH_SIZE" \
                        --min_beta 1e-5 \
                        --max_beta 1e-2 \
                        --epochs "$NUM_EPOCHS" \
                        --factor "$FACTOR" \
                        --n_head "$NUM_HEAD" \
                        --n_layer "$NUM_LAYER" \
                        --d_depth "$D_DEPTH" \
                        --h_dim "$H_DIM" \
                        --data_path "$DATA_PATH" \
                        --ckpt_dir "$CKPT_DIR" \
                        --wds "${TRAIN_EXTRA_ARGS[@]}" >> "$LOG_FILE" 2>&1

python -u -m vae.reconstruction_audit \
    --checkpoint-dir "$REPO_DIR/vae/checkpoints/$CKPT_DIR" \
    --data-path "$DATA_PATH" \
    --output-dir "$REPO_DIR/vae/checkpoints/$CKPT_DIR/reconstruction_test_10" \
    --seed 42 --num-samples 10 --gpu 0 >> "$LOG_PATH/reconstruction.log" 2>&1

python -u -m vae.finalize_training_run --run-name "$RUN_NAME" --epochs "$NUM_EPOCHS" \
    >> "$LOG_PATH/completion.log" 2>&1
