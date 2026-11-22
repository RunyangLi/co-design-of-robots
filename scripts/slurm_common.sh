#!/usr/bin/env bash
# Shared setup; sourcing this file does not install packages or start a job.

loki_fail() { printf 'Error: %s\n' "$*" >&2; return 2; }

loki_positive_integer() {
    [[ "$2" =~ ^[1-9][0-9]*$ ]] || loki_fail "$1 must be a positive integer: $2"
}

loki_job_init() {
    LOKI_JOB_DRY_RUN=0
    case "$#:${1:-}" in
        0:) ;;
        1:--dry-run) LOKI_JOB_DRY_RUN=1 ;;
        *) loki_fail 'Only --help or --dry-run is accepted; configure paths through LOKI_* variables.'; return 2 ;;
    esac
    LOKI_REPO="$(cd -- "$LOKI_PROJECT_DIR" && pwd -P)" || return
    [[ -f "$LOKI_REPO/reproduction/cluster_epoch191.py" ]] || {
        loki_fail 'Submit from the repository root, or export LOKI_PROJECT_DIR=/path/to/repository.'; return 2;
    }
    local loki_username="${USER:-$(id -un)}"
    LOKI_WORK_ROOT="${LOKI_WORK_DIR:-${SCRATCH:-/scratch/$loki_username}/loki}"
    [[ "$LOKI_WORK_ROOT" == /* ]] || { loki_fail 'LOKI_WORK_DIR must be an absolute path.'; return 2; }
    LOKI_JOB_CPUS="${LOKI_CPU_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"
    loki_positive_integer LOKI_CPU_THREADS "$LOKI_JOB_CPUS" || return
    if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]] && ((LOKI_JOB_CPUS > SLURM_CPUS_PER_TASK)); then
        loki_fail 'LOKI_CPU_THREADS exceeds the CPUs allocated by Slurm.'; return 2
    fi
    if [[ -n "${LOKI_NUM_GPUS:-}" ]]; then
        LOKI_JOB_GPUS="$LOKI_NUM_GPUS"
    elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != '-1' && "${CUDA_VISIBLE_DEVICES}" != 'NoDevFiles' ]]; then
        local -a loki_visible_devices
        IFS=',' read -r -a loki_visible_devices <<< "$CUDA_VISIBLE_DEVICES"
        LOKI_JOB_GPUS="${#loki_visible_devices[@]}"
    elif [[ "${SLURM_GPUS_ON_NODE:-}" =~ ^[1-9][0-9]*$ ]]; then
        LOKI_JOB_GPUS="$SLURM_GPUS_ON_NODE"
    else
        LOKI_JOB_GPUS=2
    fi
    loki_positive_integer LOKI_NUM_GPUS "$LOKI_JOB_GPUS" || return
    LOKI_JOB_PYTHON="${LOKI_PYTHON:-python}"
    export OMP_NUM_THREADS="$LOKI_JOB_CPUS" OPENBLAS_NUM_THREADS="$LOKI_JOB_CPUS"
    export MKL_NUM_THREADS="$LOKI_JOB_CPUS" NUMEXPR_NUM_THREADS="$LOKI_JOB_CPUS"
    export NUMEXPR_MAX_THREADS="$LOKI_JOB_CPUS" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export PYTHONPATH="$LOKI_REPO:$LOKI_REPO/metamorph:$LOKI_REPO/derl${PYTHONPATH:+:$PYTHONPATH}"
    cd -- "$LOKI_REPO" || return
    if ((LOKI_JOB_DRY_RUN)); then
        return 0
    fi
    [[ -n "${SLURM_JOB_ID:-}" ]] || {
        loki_fail 'Use sbatch to run this script, or bash SCRIPT --dry-run to inspect it.'; return 2;
    }
    command -v srun >/dev/null 2>&1 || { loki_fail 'srun is not available in this allocation.'; return 2; }
    local loki_cvd_set="${CUDA_VISIBLE_DEVICES+x}" loki_cvd_value="${CUDA_VISIBLE_DEVICES-}"
    if [[ "${LOKI_MODULE_PURGE:-1}" == 1 ]] && type module >/dev/null 2>&1; then
        module purge || return
    fi
    local loki_env_file="${LOKI_ENV_FILE:-${LOKI_ENV_PREFIX:-$LOKI_WORK_ROOT/envs/loki}/etc/loki/env.sh}"
    if [[ -f "$loki_env_file" ]]; then
        # Environment activation hooks are not uniformly compatible with nounset.
        set +u
        source "$LOKI_REPO/scripts/activate_loki_env.sh" --env-file "$loki_env_file" || return
        set -u
        LOKI_JOB_PYTHON="$LOKI_PYTHON"
    elif [[ -n "${LOKI_PYTHON:-}" ]]; then
        LOKI_JOB_PYTHON="$LOKI_PYTHON"
    else
        loki_fail "Environment file missing: $loki_env_file. Submit sbatch submit_setup.sh first, or set LOKI_ENV_FILE/LOKI_PYTHON."; return 2
    fi
    # Restore the allocation's mask exactly, even if old activation hooks have GPU variables.
    if [[ "$loki_cvd_set" == x ]]; then
        export CUDA_VISIBLE_DEVICES="$loki_cvd_value"
    else
        unset CUDA_VISIBLE_DEVICES
    fi
    command -v "$LOKI_JOB_PYTHON" >/dev/null 2>&1 || { loki_fail "Python not found: $LOKI_JOB_PYTHON"; return 2; }
    export PYTHONPATH="$LOKI_REPO:$LOKI_REPO/metamorph:$LOKI_REPO/derl${PYTHONPATH:+:$PYTHONPATH}"
    export OMP_NUM_THREADS="$LOKI_JOB_CPUS" OPENBLAS_NUM_THREADS="$LOKI_JOB_CPUS"
    export MKL_NUM_THREADS="$LOKI_JOB_CPUS" NUMEXPR_NUM_THREADS="$LOKI_JOB_CPUS"
    export NUMEXPR_MAX_THREADS="$LOKI_JOB_CPUS"
    export PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
    mkdir -p -- "$LOKI_WORK_ROOT"
}

loki_require_file() {
    if [[ ! -s "$1" ]]; then
        if ((LOKI_JOB_DRY_RUN)); then
            printf 'Dry run: input is not present here: %s\n' "$1" >&2
        else
            loki_fail "Input file missing: $1"; return 2
        fi
    fi
}

loki_execute() {
    printf 'Repository: %s\nWork directory: %s\n' "$LOKI_REPO" "$LOKI_WORK_ROOT"
    printf 'CPUs: %s\nVisible GPUs requested: %s\n' "$LOKI_JOB_CPUS" "$LOKI_JOB_GPUS"
    printf 'CUDA_VISIBLE_DEVICES: %s\n' "${CUDA_VISIBLE_DEVICES-<Slurm/default visibility>}"
    printf 'Command:'
    printf ' %q' "$LOKI_JOB_PYTHON" "$@"
    printf '\n'
    if ((LOKI_JOB_DRY_RUN)); then
        printf 'Dry run only: no environment activation, CUDA calls, files written or job submitted.\n'
        return 0
    fi
    printf 'Started: %s\nNode: %s\n' "$(date -Is)" "$(hostname)"
    srun --ntasks=1 --cpus-per-task="$LOKI_JOB_CPUS" "$LOKI_JOB_PYTHON" "$@"
}
