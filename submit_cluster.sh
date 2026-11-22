#!/usr/bin/env bash
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --time=02:00:00
#SBATCH --output=cluster_%j.out
#SBATCH --error=cluster_%j.err
#SBATCH --job-name=loki_cluster

set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Submit from the repository root: sbatch submit_cluster.sh
Preview without loading Torch or submitting: bash submit_cluster.sh --dry-run

Defaults: two GPUs (any available model), 32 CPUs, 128G RAM, 2 hours.
Site limits still apply; the time request is a limit, not a runtime estimate.
Override Slurm resources on the sbatch command line; scripts never submit jobs.
Environment options:
  LOKI_PROJECT_DIR       Repository root; defaults to Slurm submit directory.
  LOKI_WORK_DIR          Working area; default $SCRATCH/loki or /scratch/$USER/loki.
  LOKI_ENV_FILE          Generated environment file from setup_server_env.sh.
  LOKI_PYTHON            Existing Python executable, if not using the env file.
  LOKI_NUM_GPUS          Number of visible GPUs to use (normally inferred).
  LOKI_CPU_THREADS       CPU threads, no more than Slurm allocated CPUs.
  LOKI_DATA_TAR          Original 500k tar; default <repo>/official_1m_selected_500k.tar.
  LOKI_VAE_CHECKPOINT    Default <repo>/pretrained/vae_epoch191/model.pt.
  LOKI_CLUSTER_OUT_DIR   Default <work>/runs/cluster_<jobid>/clustering.
  LOKI_BATCH_SIZE        Samples per GPU worker batch, default 4096.
  LOKI_EXPECTED_SAMPLES  Strict expected sample count, default 500000.
Outputs: latents, keys, labels, centers, and all 40 cluster_tars for RL.
Multi-GPU uses independent worker RNG streams; no single-GPU bitwise claim.
HELP
    exit 0
fi
LOKI_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOKI_PROJECT_DIR="${LOKI_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$LOKI_SCRIPT_ROOT}}"
source "$LOKI_PROJECT_DIR/scripts/slurm_common.sh"
loki_job_init "$@"
LOKI_CHECKPOINT="${LOKI_VAE_CHECKPOINT:-$LOKI_REPO/pretrained/vae_epoch191/model.pt}"
LOKI_DATASET="${LOKI_DATA_TAR:-$LOKI_REPO/official_1m_selected_500k.tar}"
LOKI_CLUSTER_OUTPUT="${LOKI_CLUSTER_OUT_DIR:-$LOKI_WORK_ROOT/runs/cluster_${SLURM_JOB_ID:-preview}/clustering}"
loki_require_file "$LOKI_CHECKPOINT"
loki_require_file "$LOKI_DATASET"
printf 'New clustering output: %s\nRL input after completion: %s/cluster_tars\n' "$LOKI_CLUSTER_OUTPUT" "$LOKI_CLUSTER_OUTPUT"
loki_execute -u -m reproduction.cluster_epoch191 \
    --checkpoint "$LOKI_CHECKPOINT" \
    --data-tar "$LOKI_DATASET" \
    --out-dir "$LOKI_CLUSTER_OUTPUT" \
    --num-gpus "$LOKI_JOB_GPUS" \
    --device cuda:0 \
    --cpu-threads "$LOKI_JOB_CPUS" \
    --batch-size "${LOKI_BATCH_SIZE:-4096}" \
    --expected-samples "${LOKI_EXPECTED_SAMPLES:-500000}" \
    --n-clusters 40 --seed 0 --stop-after artifacts
