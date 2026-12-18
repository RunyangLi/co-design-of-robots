#!/usr/bin/env bash
# Workstation setup for the critic experiments: a new conda env, no sudo, existing envs untouched.
# Package pins follow scripts/setup_server_env.sh and migration/server-runtime-requirements.txt.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
ENV_NAME=${LOKI_CRITIC_ENV:-loki-critic}
MAMBA=${MAMBA_EXE:-$(command -v mamba || command -v conda)}
BASE="$(cd -- "$(dirname -- "$MAMBA")/.." && pwd -P)"
PREFIX="$BASE/envs/$ENV_NAME"
NATIVE="$PREFIX/share/loki-native"
MUJOCO_URL=https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
MUJOCO_SHA=a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012
TORCH_INDEX=${LOKI_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}

step() { printf '\n===== %s =====\n' "$*"; }

step "conda environment $PREFIX"
if [[ ! -d $PREFIX/conda-meta ]]; then
    "$MAMBA" create --yes --name "$ENV_NAME" --override-channels --channel conda-forge \
        --strict-channel-priority python=3.8.20 pip=24.0 wheel=0.43.0 \
        mesalib=25.0.5 glew=2.2.0 libglvnd=1.7.0 libgl-devel=1.7.0 glfw=3.4 \
        patchelf=0.17.2 gcc_linux-64=12.4.0 gxx_linux-64=12.4.0 pkg-config
fi
PY="$PREFIX/bin/python"
[[ $("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])') == 3.8 ]]

step "MuJoCo 2.1.0"
mkdir -p "$NATIVE/downloads"
ARCHIVE="$NATIVE/downloads/mujoco210-linux-x86_64.tar.gz"
if [[ ! -d $NATIVE/mujoco210 ]]; then
    if [[ ! -f $ARCHIVE ]]; then
        curl --fail --location --retry 3 --output "$ARCHIVE.partial" "$MUJOCO_URL"
        mv "$ARCHIVE.partial" "$ARCHIVE"
    fi
    echo "$MUJOCO_SHA  $ARCHIVE" | sha256sum --check -
    tar -xzf "$ARCHIVE" -C "$NATIVE"
fi
for required in "$NATIVE/mujoco210/bin/libmujoco210.so" "$NATIVE/mujoco210/bin/libglewosmesa.so" \
    "$PREFIX/lib/libOSMesa.so" "$PREFIX/lib/libGL.so" "$PREFIX/include/GL/osmesa.h" "$PREFIX/include/GL/glew.h"; do
    [[ -f $required ]] || { echo "missing native dependency: $required" >&2; exit 1; }
done

step "python packages"
# shellcheck disable=SC1091
source "$ROOT/scripts/activate_critic_env.sh"
"$PY" -m pip install setuptools==65.7.0 Cython==0.29.37
"$PY" -m pip install --requirement "$ROOT/migration/server-runtime-requirements.txt"
"$PY" -m pip install --index-url "$TORCH_INDEX" torch==2.4.1+cu124 torchvision==0.19.1+cu124 torchaudio==2.4.1+cu124
"$PY" -m pip install --no-deps --no-build-isolation mujoco-py==2.1.2.14
"$PY" -m pip check || true

step "first mujoco_py import (compiles the extension)"
cd "$ROOT/metamorph"
"$PY" - <<'PY'
import torch, mujoco_py, gym
import metamorph.envs  # must come before derl: both register Unimal-v0
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("mujoco_py", mujoco_py.__version__)
print("Unimal-v0 ->", gym.envs.registry.spec("Unimal-v0").entry_point)
PY
step "done"
