#!/usr/bin/env bash
# User-space Linux x86_64 environment; never requests a GPU or imports mujoco_py.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_server_env.sh [options]

Install the Loki Python 3.8 / Torch 2.4.1 cu124 / MuJoCo 2.1 environment.
No sudo, module names, CUDA toolkit installation, or GPU checks are used.
This installs packages but does not compile/import mujoco_py or run simulation.

  --work-dir DIR       Scratch workspace (LOKI_WORK_DIR, SCRATCH/loki,
                       then /scratch/$USER/loki; no automatic home fallback)
  --prefix DIR         Conda environment (LOKI_ENV_PREFIX or WORK/envs/loki)
  --native-dir DIR     Native files (LOKI_NATIVE_DIR or PREFIX/share/loki-native)
  --env-file FILE      Generated source file (LOKI_ENV_FILE or PREFIX/etc/loki/env.sh)
  --conda-exe FILE     Existing conda executable; otherwise discover it
  --bootstrap-conda    If conda is absent, install pinned official Miniforge in
                       WORK/bootstrap/miniforge3 (no conda init / shell edits)
  --requirements FILE Override migration/server-runtime-requirements.txt
  --dry-run           Print the plan; no writes, installs, downloads, or imports
  -h, --help          Show help

Example:
  bash scripts/setup_server_env.sh --work-dir /scratch/$USER/loki --bootstrap-conda
  source scripts/activate_loki_env.sh --work-dir /scratch/$USER/loki

Explicit paths take precedence over environment variables. Re-running installs
the same pins. An incompatible existing prefix or MuJoCo tree is not replaced.
Use a new --prefix to keep a different existing environment.
EOF
}
die() { printf 'setup_server_env: %s\n' "$*" >&2; exit 1; }
need_arg() { [[ $# -ge 2 && -n $2 ]] || die "Missing value for $1"; }
absolute() { readlink -m -- "$1"; }
show_cmd() { printf '  '; printf '%q ' "$@"; printf '\n'; }
run() { show_cmd "$@"; "$@"; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
work_dir=${LOKI_WORK_DIR:-${SCRATCH:+${SCRATCH%/}/loki}}
work_dir=${work_dir:-/scratch/${USER:-$(id -un)}/loki}
prefix=${LOKI_ENV_PREFIX:-}
native_dir=${LOKI_NATIVE_DIR:-}
env_file=${LOKI_ENV_FILE:-}
conda_exe=${CONDA_EXE:-}
requirements=$repo_dir/migration/server-runtime-requirements.txt
dry_run=0
bootstrap=0
conda_explicit=0
prefix_explicit=0
native_explicit=0
env_file_explicit=0
while (($#)); do
    case $1 in
        --work-dir) need_arg "$@"; work_dir=$2; shift 2 ;;
        --prefix) need_arg "$@"; prefix=$2; prefix_explicit=1; shift 2 ;;
        --native-dir) need_arg "$@"; native_dir=$2; native_explicit=1; shift 2 ;;
        --env-file) need_arg "$@"; env_file=$2; env_file_explicit=1; shift 2 ;;
        --conda-exe) need_arg "$@"; conda_exe=$2; conda_explicit=1; shift 2 ;;
        --requirements) need_arg "$@"; requirements=$2; shift 2 ;;
        --bootstrap-conda) bootstrap=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
done
if ((prefix_explicit)); then
    # A new CLI prefix must not rewrite an inherited old env's activation file.
    if ((!native_explicit)); then native_dir=; fi
    if ((!env_file_explicit)); then env_file=; fi
fi
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die 'Requires Linux x86_64.'
work_dir=$(absolute "$work_dir")
prefix=$(absolute "${prefix:-$work_dir/envs/loki}")
native_dir=$(absolute "${native_dir:-$prefix/share/loki-native}")
env_file=$(absolute "${env_file:-$prefix/etc/loki/env.sh}")
requirements=$(absolute "$requirements")
for path in "$work_dir" "$prefix" "$native_dir" "$env_file"; do
    [[ $path != / && $path != *$'\n'* ]] || die 'Unsafe root or newline in destination path.'
done
[[ -f $requirements ]] || die "Requirements not found: $requirements"

# Discover executable paths, without sourcing site configuration or guessing modules.
if [[ -n $conda_exe && ! -x $conda_exe ]]; then
    if ((conda_explicit)); then die "Not an executable: $conda_exe"; fi
    conda_exe=
fi
if [[ -z $conda_exe ]]; then
    candidates=("$work_dir/bootstrap/miniforge3/bin/conda")
    if command -v conda >/dev/null 2>&1; then
        found_conda=$(type -P conda || true)
        [[ -z $found_conda ]] || candidates+=("$found_conda")
    fi
    for conda_root in "${CONDA_PREFIX:-}" "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/mambaforge"; do
        [[ -z $conda_root ]] || candidates+=("$conda_root/bin/conda" "$conda_root/condabin/conda")
    done
    for candidate in "${candidates[@]}"; do
        if [[ -x $candidate ]]; then conda_exe=$candidate; break; fi
    done
fi
bootstrap_prefix=$work_dir/bootstrap/miniforge3
miniforge_url=https://github.com/conda-forge/miniforge/releases/download/24.7.1-2/Miniforge3-24.7.1-2-Linux-x86_64.sh
# Official accompanying .sha256 asset (conda-forge/miniforge release 24.7.1-2).
miniforge_sha=636f7faca2d51ee42b4640ce160c751a46d57621ef4bf14378704c87c5db4fe3
mujoco_url=https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
# Official accompanying .sha256 asset (google-deepmind/mujoco release 2.1.0).
mujoco_sha=a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012
mujoco_dir=$native_dir/mujoco210
mujoco_archive=$native_dir/downloads/mujoco210-linux-x86_64.tar.gz

# Mesa 25.1 removed OSMesa. 25.0.5 contains the CPU-renderer library/headers.
# Names/versions checked against conda-forge's official package metadata.
# libgl-devel is separate: mesalib provides OSMesa, not the GLVND GL link target.
conda_packages=(python=3.8.20 pip=24.0 wheel=0.43.0
    mesalib=25.0.5 glew=2.2.0 libglvnd=1.7.0 libgl-devel=1.7.0 glfw=3.4
    patchelf=0.17.2 gcc_linux-64=12.4.0 gxx_linux-64=12.4.0 pkg-config)
printf 'Loki server environment plan:\n  work=%s\n  prefix=%s\n  native=%s\n  env_file=%s\n' \
    "$work_dir" "$prefix" "$native_dir" "$env_file"
if [[ -z $conda_exe ]]; then
    if ((bootstrap)); then
        conda_exe=$bootstrap_prefix/bin/conda
        printf '  Bootstrap official Miniforge 24.7.1-2: %s\n  SHA256: %s\n' "$miniforge_url" "$miniforge_sha"
    elif ((dry_run)); then
        conda_exe='<conda-executable>'
        printf '  Conda absent: rerun with --bootstrap-conda or --conda-exe /path/to/conda.\n'
    else
        die "Conda not found. Run: bash '$script_dir/setup_server_env.sh' --work-dir '$work_dir' --bootstrap-conda ; or supply --conda-exe /path/to/conda"
    fi
fi
conda_action=create
[[ ! -d $prefix/conda-meta ]] || conda_action=install
show_cmd "$conda_exe" "$conda_action" --yes --prefix "$prefix" --override-channels --channel conda-forge --strict-channel-priority "${conda_packages[@]}"
printf '  Validate/download official MuJoCo archive: %s\n  SHA256: %s\n' "$mujoco_url" "$mujoco_sha"
printf '  Safely extract only mujoco210/ into %s (never replace an incompatible tree).\n' "$native_dir"
printf '  Check OSMesa/GL/GLEW headers and libraries, then write %s.\n' "$env_file"
show_cmd "$prefix/bin/python" -m pip install --index-url https://pypi.org/simple setuptools==65.7.0 Cython==0.29.37
show_cmd "$prefix/bin/python" -m pip install --index-url https://pypi.org/simple --requirement "$requirements"
show_cmd "$prefix/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.1+cu124 torchvision==0.19.1+cu124 torchaudio==2.4.1+cu124
show_cmd "$prefix/bin/python" -m pip install --index-url https://pypi.org/simple --no-deps --no-build-isolation mujoco-py==2.1.2.14
if ((dry_run)); then
    printf 'Dry run complete: nothing installed, downloaded, imported, or written.\n'
    exit 0
fi

command -v curl >/dev/null || die 'curl is required for verified HTTPS downloads.'
command -v sha256sum >/dev/null || die 'sha256sum is required.'
if [[ -e $prefix && ! -d $prefix/conda-meta ]]; then
    # A present, empty directory is acceptable to conda create.
    [[ -d $prefix && -z $(ls -A -- "$prefix") ]] || die "Existing non-conda prefix: $prefix"
fi
if [[ -x $prefix/bin/python ]]; then
    [[ $("$prefix/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])') == 3.8 ]] \
        || die "Existing prefix is not Python 3.8; choose a new --prefix: $prefix"
fi
if [[ -e $env_file ]] && ! head -n 1 -- "$env_file" | grep -Fq '# Generated by Loki setup_server_env.sh'; then
    die "Refusing to overwrite an unmanaged env file: $env_file"
fi
mkdir -p -- "$work_dir/cache/conda-pkgs" "$work_dir/cache/pip" "$work_dir/tmp"
export CONDA_PKGS_DIRS=$work_dir/cache/conda-pkgs
export PIP_CACHE_DIR=$work_dir/cache/pip
export TMPDIR=$work_dir/tmp
download_checked() {
    local url=$1 destination=$2 expected=$3 actual part
    if [[ ! -f $destination ]]; then
        part=$destination.partial.$$
        if ! curl --fail --location --retry 3 --proto '=https' --proto-redir '=https' --tlsv1.2 --output "$part" "$url"; then
            rm -f -- "$part"; die "Download failed: $url"
        fi
        actual=$(sha256sum -- "$part"); actual=${actual%% *}
        if [[ $actual != "$expected" ]]; then rm -f -- "$part"; die "SHA256 mismatch for $url"; fi
        mv -- "$part" "$destination"
    fi
    actual=$(sha256sum -- "$destination"); actual=${actual%% *}
    [[ $actual == "$expected" ]] || die "SHA256 mismatch in existing download: $destination (preserved; inspect it manually)"
}
if [[ ! -x $conda_exe ]]; then
    ((bootstrap)) || die "Conda vanished: $conda_exe"
    [[ ! -e $bootstrap_prefix ]] || die "Incomplete existing bootstrap prefix: $bootstrap_prefix (preserved)"
    mkdir -p -- "$work_dir/bootstrap"
    installer=$work_dir/bootstrap/Miniforge3-24.7.1-2-Linux-x86_64.sh
    download_checked "$miniforge_url" "$installer" "$miniforge_sha"
    run bash "$installer" -b -p "$bootstrap_prefix"
fi
run "$conda_exe" "$conda_action" --yes --prefix "$prefix" --override-channels --channel conda-forge --strict-channel-priority "${conda_packages[@]}"
mkdir -p -- "$native_dir/downloads"

if [[ ! -e $mujoco_dir ]]; then
    download_checked "$mujoco_url" "$mujoco_archive" "$mujoco_sha"
    "$prefix/bin/python" - "$mujoco_archive" "$native_dir" <<'PY'
import os, posixpath, shutil, sys, tarfile, tempfile
from pathlib import Path
archive, native = sys.argv[1:]
destination = Path(native) / "mujoco210"
staging = Path(tempfile.mkdtemp(prefix=".mujoco210.extract.", dir=native))
try:
    with tarfile.open(archive, "r:gz") as tf:
        members, names, links = tf.getmembers(), {}, set()
        for m in members:
            raw = m.name.rstrip("/")
            parts = raw.split("/")
            if not raw or raw.startswith("/") or ".." in parts or "\\" in raw:
                raise ValueError("Unsafe archive member: " + repr(m.name))
            name = posixpath.normpath(raw)
            if name.split("/")[0] != "mujoco210":
                raise ValueError("Unexpected archive root: " + repr(m.name))
            if not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
                raise ValueError("Device/FIFO/unsupported member: " + repr(m.name))
            if name in names and not (m.isdir() and names[name].isdir()):
                raise ValueError("Duplicate archive member: " + repr(name))
            names[name] = m
            if m.issym():
                links.add(name)
            if m.issym() or m.islnk():
                target = m.linkname
                if not target or target.startswith("/") or "\\" in target:
                    raise ValueError("Unsafe link: " + repr(name))
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target) if m.issym() else target)
                if resolved.split("/")[0] != "mujoco210":
                    raise ValueError("Escaping archive link: " + repr(name))
        for name, m in names.items():
            parent = posixpath.dirname(name)
            while parent:
                if parent in links:
                    raise ValueError("Archive writes through symlink: " + repr(name))
                parent = posixpath.dirname(parent)
            if m.islnk():
                target = posixpath.normpath(m.linkname)
                visited = {name}
                while target in names and names[target].islnk():
                    if target in visited:
                        raise ValueError("Hardlink cycle: " + repr(name))
                    visited.add(target)
                    target = posixpath.normpath(names[target].linkname)
                if target not in names or not names[target].isfile():
                    raise ValueError("Hardlink has no regular target: " + repr(name))
        tf.extractall(str(staging), members=members)
    if destination.exists() or destination.is_symlink():
        raise RuntimeError("Destination appeared during extraction; refusing replacement")
    os.rename(str(staging / "mujoco210"), str(destination))
finally:
    shutil.rmtree(str(staging))
PY
fi
# Check version before reuse; never delete/rename another user's MuJoCo tree.
[[ -d $mujoco_dir && ! -L $mujoco_dir ]] || die "MuJoCo target is not a real directory: $mujoco_dir"
[[ -f $mujoco_dir/include/mujoco.h ]] || die "MuJoCo headers missing: $mujoco_dir"
grep -Eq '^#define[[:space:]]+mjVERSION_HEADER[[:space:]]+210([[:space:]]|$)' "$mujoco_dir/include/mujoco.h" \
    || die "Existing MuJoCo tree is not version 2.1.0: $mujoco_dir"
for required in "$mujoco_dir/bin/libmujoco210.so" "$mujoco_dir/bin/libglewosmesa.so" \
    "$prefix/lib/libOSMesa.so" "$prefix/lib/libGL.so" "$prefix/include/GL/osmesa.h" "$prefix/include/GL/glew.h"; do
    [[ -f $required ]] || die "Native dependency missing: $required"
done

# No conda shell hook needed at runtime; export the complete user-space toolchain.
# This also avoids importing environment variables saved by unrelated conda envs.
mkdir -p -- "$(dirname -- "$env_file")"
env_tmp=$env_file.partial.$$
{
    printf '# Generated by Loki setup_server_env.sh; source this Bash file.\n'
    printf 'export LOKI_WORK_DIR=%q\n' "$work_dir"
    printf 'export LOKI_ENV_PREFIX=%q\n' "$prefix"
    printf 'export LOKI_NATIVE_DIR=%q\n' "$native_dir"
    printf 'export LOKI_ENV_FILE=%q\n' "$env_file"
    printf 'export LOKI_PYTHON=%q\n' "$prefix/bin/python"
    printf 'export MUJOCO_PY_MUJOCO_PATH=%q\n' "$mujoco_dir"
    cat <<'EOF'
export PATH="$LOKI_ENV_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$LOKI_ENV_PREFIX/lib:$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$LOKI_ENV_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="$LOKI_ENV_PREFIX/include${CPATH:+:$CPATH}"
export PKG_CONFIG_PATH="$LOKI_ENV_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export CC="$LOKI_ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc"
export CXX="$LOKI_ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export CONDA_BUILD_SYSROOT="$LOKI_ENV_PREFIX/x86_64-conda-linux-gnu/sysroot"
export MUJOCO_PY_FORCE_CPU=1
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS="${LOKI_RENDER_THREADS:-1}"
export PIP_CACHE_DIR="$LOKI_WORK_DIR/cache/pip"
export TMPDIR="$LOKI_WORK_DIR/tmp"
EOF
} > "$env_tmp"
chmod 644 -- "$env_tmp"
mv -- "$env_tmp" "$env_file"
# shellcheck disable=SC1090
source "$env_file"
[[ -x $CC && -x $CXX ]] || die 'Conda compiler wrappers missing.'
run "$LOKI_PYTHON" -m pip install --index-url https://pypi.org/simple setuptools==65.7.0 Cython==0.29.37
run "$LOKI_PYTHON" -m pip install --index-url https://pypi.org/simple --requirement "$requirements"
run "$LOKI_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.1+cu124 torchvision==0.19.1+cu124 torchaudio==2.4.1+cu124
# Native prerequisites and Cython are in place before this legacy package.
run "$LOKI_PYTHON" -m pip install --index-url https://pypi.org/simple --no-deps --no-build-isolation mujoco-py==2.1.2.14
run "$LOKI_PYTHON" -m pip check
"$LOKI_PYTHON" - "$prefix/etc/loki/install_state.json" "$requirements" "$mujoco_sha" <<'PY'
import hashlib, importlib.metadata, json, os, sys, time
from pathlib import Path
out, requirements, archive_sha = sys.argv[1:]
expected = {"torch": "2.4.1+cu124", "torchvision": "0.19.1+cu124", "torchaudio": "2.4.1+cu124",
            "mujoco-py": "2.1.2.14", "Cython": "0.29.37", "numpy": "1.23.1", "scikit-learn": "1.3.2"}
actual = {name: importlib.metadata.version(name) for name in expected}
if actual != expected:
    raise RuntimeError("Unexpected package metadata versions: " + repr(actual))
data = {"created_unix": time.time(), "python": sys.version, "packages": actual,
        "requirements_sha256": hashlib.sha256(Path(requirements).read_bytes()).hexdigest(),
        "official_mujoco_archive_sha256": archive_sha,
        "mujoco_tree_validation": "mjVERSION_HEADER=210 and native libraries present; existing trees are not rehashed",
        "runtime_compile_and_simulation_tested": False, "gpu_queried_or_used": False,
        "env_file": os.environ["LOKI_ENV_FILE"]}
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(data, indent=2) + "\n")
PY
printf '\nInstalled package metadata and native paths verified.\n'
printf 'First mujoco_py import/build and a simulation check are deferred to an allocated CPU job.\n'
printf 'Activate: source %q --env-file %q\n' "$script_dir/activate_loki_env.sh" "$env_file"
if [[ $env_file != "$prefix/etc/loki/env.sh" ]]; then
    printf 'Custom env-file: export LOKI_ENV_FILE=%q before submitting jobs.\n' "$env_file"
fi
