#!/usr/bin/env bash
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=setup_%j.out
#SBATCH --error=setup_%j.err
#SBATCH --job-name=loki_setup

# CPU allocation only. No GPU request, CUDA check, simulation or training.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Create the Loki environment using ASU's provided Mamba module in a CPU job:
  sbatch submit_setup.sh
Preview only, without loading modules or installing packages:
  bash submit_setup.sh --dry-run

Submit from the repository root, or set LOKI_PROJECT_DIR explicitly.
LOKI_WORK_DIR defaults to $SCRATCH/loki or /scratch/$USER/loki.
Installer options may follow the script name, for example:
  sbatch submit_setup.sh --prefix /scratch/USER/loki/envs/custom
  bash scripts/setup_server_env.sh --help

This job loads mamba/latest, uses a private environment prefix, and never
installs a separate Conda/Miniforge manager or edits shell startup files.
Wait for installation to succeed before submitting clustering or RL.
HELP
    exit 0
fi
LOKI_SETUP_SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
LOKI_SETUP_REPO="${LOKI_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$LOKI_SETUP_SCRIPT_ROOT}}"
cd -- "$LOKI_SETUP_REPO"
[[ -f scripts/setup_server_env.sh ]] || {
    printf 'Error: submit from the Loki repository root, or set LOKI_PROJECT_DIR.\n' >&2; exit 2;
}
LOKI_SETUP_DRY_RUN=0
for LOKI_SETUP_ARGUMENT in "$@"; do
    [[ "$LOKI_SETUP_ARGUMENT" != --dry-run ]] || LOKI_SETUP_DRY_RUN=1
done
if ((LOKI_SETUP_DRY_RUN)); then
    printf 'CPU job plan: module purge; module load mamba/latest; run installer. No GPU requested.\n'
    bash scripts/setup_server_env.sh "$@"
    exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || {
    printf 'Error: ASU requires package installation on a compute node. Run sbatch submit_setup.sh, or use --dry-run to inspect.\n' >&2
    exit 2
}
type module >/dev/null 2>&1 || {
    printf 'Error: module command unavailable; initialize the ASU module environment.\n' >&2; exit 2;
}
module purge
module load mamba/latest
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
printf 'Setup job: %s\nNode: %s\nStarted: %s\n' "$SLURM_JOB_ID" "$(hostname)" "$(date -Is)"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}" \
    bash scripts/setup_server_env.sh "$@"
printf 'Environment installation finished: %s\n' "$(date -Is)"
