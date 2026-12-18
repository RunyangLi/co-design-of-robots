#!/usr/bin/env bash
# Source this file: selects the loki-critic environment for training and evaluation.
# It only changes the current shell; it does not run conda activate or touch other envs.
_critic_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
_critic_prefix="${LOKI_CRITIC_PREFIX:-}"
if [[ -z $_critic_prefix ]]; then
    _critic_conda="$(command -v mamba || command -v conda)"
    _critic_prefix="$(cd -- "$(dirname -- "$_critic_conda")/.." && pwd -P)/envs/${LOKI_CRITIC_ENV:-loki-critic}"
fi
if [[ ! -x $_critic_prefix/bin/python ]]; then
    echo "activate_critic_env: environment not found: $_critic_prefix (run scripts/setup_critic_env.sh)" >&2
    return 1 2>/dev/null || exit 1
fi
export LOKI_ROOT="$_critic_root"
export LOKI_ENV_PREFIX="$_critic_prefix"
export LOKI_PYTHON="$_critic_prefix/bin/python"
export MUJOCO_PY_MUJOCO_PATH="$_critic_prefix/share/loki-native/mujoco210"
export PATH="$_critic_prefix/bin:$PATH"
export LD_LIBRARY_PATH="$_critic_prefix/lib:$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$_critic_prefix/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="$_critic_prefix/include${CPATH:+:$CPATH}"
export PKG_CONFIG_PATH="$_critic_prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export CC="$_critic_prefix/bin/x86_64-conda-linux-gnu-cc"
export CXX="$_critic_prefix/bin/x86_64-conda-linux-gnu-c++"
export CONDA_BUILD_SYSROOT="$_critic_prefix/x86_64-conda-linux-gnu/sysroot"
export MUJOCO_PY_FORCE_CPU=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPATH="$_critic_root:$_critic_root/metamorph:$_critic_root/derl${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE="${WANDB_MODE:-disabled}" WANDB_DISABLED="${WANDB_DISABLED:-true}"
unset _critic_root _critic_prefix _critic_conda
