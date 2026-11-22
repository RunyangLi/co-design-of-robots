#!/usr/bin/env bash
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=1-00:00:00
#SBATCH --output=rl_%j.out
#SBATCH --error=rl_%j.err
#SBATCH --job-name=loki_evolution

set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Submit only when ready to train:
  export LOKI_CLUSTER_TAR_DIR=/scratch/USER/loki/runs/cluster_JOBID/clustering/cluster_tars
  sbatch submit_rl.sh
Preview only: bash submit_rl.sh --dry-run

LOKI_CLUSTER_TAR_DIR is mandatory and selects the NEW clustering result.
Common paths/environment: bash submit_cluster.sh --help
Additional options:
  LOKI_CLUSTERS       Cluster list/ranges separated by spaces or commas, default 0-39.
  LOKI_SEEDS          Seeds separated by spaces or commas, default 3429.
  LOKI_PER_GPU        Concurrent independent policies per GPU, default 1.
  LOKI_RL_OUT_DIR     Default <work>/runs/rl_<jobid>; set explicitly for resume.
  LOKI_VAE_DIR        Default <repo>/pretrained/vae_epoch191.
  LOKI_RESUME_STATE   auto (default) or none. Completed jobs are revalidated.

Different GPUs train different clusters. No cross-cluster gradient averaging.
This script does not automatically submit itself or launch downstream evaluation.
A 24h allocation is a limit, not a promise that full-budget training will finish.
HELP
    exit 0
fi
LOKI_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOKI_PROJECT_DIR="${LOKI_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$LOKI_SCRIPT_ROOT}}"
source "$LOKI_PROJECT_DIR/scripts/slurm_common.sh"
loki_job_init "$@"
[[ -n "${LOKI_CLUSTER_TAR_DIR:-}" ]] || {
    loki_fail 'Export LOKI_CLUSTER_TAR_DIR=/path/to/NEW/clustering/cluster_tars first.'; exit 2;
}
LOKI_RL_OUTPUT="${LOKI_RL_OUT_DIR:-$LOKI_WORK_ROOT/runs/rl_${SLURM_JOB_ID:-preview}}"
LOKI_VAE_DIRECTORY="${LOKI_VAE_DIR:-$LOKI_REPO/pretrained/vae_epoch191}"
read -r -a LOKI_CLUSTER_SELECTION <<< "${LOKI_CLUSTERS:-0-39}"
read -r -a LOKI_SEED_SELECTION <<< "${LOKI_SEEDS:-3429}"
(( ${#LOKI_CLUSTER_SELECTION[@]} && ${#LOKI_SEED_SELECTION[@]} )) || {
    loki_fail 'LOKI_CLUSTERS and LOKI_SEEDS must not contain only whitespace.'; exit 2;
}
loki_require_file "$LOKI_VAE_DIRECTORY/model.pt"
printf 'New cluster input: %s\nRL output: %s\n' "$LOKI_CLUSTER_TAR_DIR" "$LOKI_RL_OUTPUT"
loki_execute -u -m reproduction.parallel_rl \
    --cluster-tar-dir "$LOKI_CLUSTER_TAR_DIR" \
    --vae-path "$LOKI_VAE_DIRECTORY" \
    --output-root "$LOKI_RL_OUTPUT" \
    --clusters "${LOKI_CLUSTER_SELECTION[@]}" \
    --seeds "${LOKI_SEED_SELECTION[@]}" \
    --num-gpus "$LOKI_JOB_GPUS" \
    --per-gpu "${LOKI_PER_GPU:-1}" \
    --resume-state "${LOKI_RESUME_STATE:-auto}"
