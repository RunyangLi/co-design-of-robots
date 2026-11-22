#!/usr/bin/env bash
# ASU Sol user-space environment; never requests a GPU or imports mujoco_py.
# Site instructions: https://docs.rc.asu.edu/mamba/
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_server_env.sh [options]

Install the Loki Python 3.8 / Torch 2.4.1 cu124 / MuJoCo 2.1 environment.
Run inside an allocated CPU job: sbatch submit_setup.sh
Uses ASU Sol's module load mamba/latest and source activate PREFIX.
No sudo, private manager installation, CUDA toolkit install, or GPU check.
This installs packages but does not compile/import mujoco_py or run simulation.

  --work-dir DIR       Scratch workspace (LOKI_WORK_DIR, SCRATCH/loki,
                       then /scratch/$USER/loki; no automatic home fallback)
  --prefix DIR         Mamba environment (LOKI_ENV_PREFIX or WORK/envs/loki)
  --native-dir DIR     Native files (LOKI_NATIVE_DIR or PREFIX/share/loki-native)
  --env-file FILE      Generated source file (LOKI_ENV_FILE or PREFIX/etc/loki/env.sh)
  --mamba-exe FILE     Existing mamba executable (MAMBA_EXE or PATH);
                       otherwise load the site module mamba/latest
  --requirements FILE Override migration/server-runtime-requirements.txt
  --dry-run           Print the plan; no writes, installs, downloads, or imports
  -h, --help          Show help

Example:
  bash scripts/setup_server_env.sh --dry-run --work-dir /scratch/$USER/loki
  sbatch submit_setup.sh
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
mamba_exe=${MAMBA_EXE:-}
requirements=$repo_dir/migration/server-runtime-requirements.txt
dry_run=0
mamba_explicit=0
prefix_explicit=0
native_explicit=0
env_file_explicit=0
while (($#)); do
    case $1 in
        --work-dir) need_arg "$@"; work_dir=$2; shift 2 ;;
        --prefix) need_arg "$@"; prefix=$2; prefix_explicit=1; shift 2 ;;
        --native-dir) need_arg "$@"; native_dir=$2; native_explicit=1; shift 2 ;;
        --env-file) need_arg "$@"; env_file=$2; env_file_explicit=1; shift 2 ;;
        --mamba-exe) need_arg "$@"; mamba_exe=$2; mamba_explicit=1; shift 2 ;;
        --requirements) need_arg "$@"; requirements=$2; shift 2 ;;
        --conda-exe|--bootstrap-conda)
            die "$1 was removed for ASU Sol. Use site Mamba (module load mamba/latest), optionally --mamba-exe /path/to/mamba; submit installation with sbatch submit_setup.sh." ;;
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

# Discovery never loads modules. Actual site activation happens after --dry-run.
if [[ -n $mamba_exe && ! -x $mamba_exe ]]; then
    resolved_mamba=$(type -P -- "$mamba_exe" || true)
    if [[ -n $resolved_mamba ]]; then mamba_exe=$resolved_mamba
    elif ((mamba_explicit)); then die "Not an executable: $mamba_exe"
    else mamba_exe=
    fi
fi
if [[ -z $mamba_exe ]]; then mamba_exe=$(type -P mamba || true); fi
mamba_module=mamba/latest
load_site_module=0
if [[ -z $mamba_exe || -z $(type -P activate || true) ]]; then load_site_module=1; fi
mujoco_url=https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
# Official accompanying .sha256 asset (google-deepmind/mujoco release 2.1.0).
mujoco_sha=a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012
mujoco_dir=$native_dir/mujoco210
mujoco_archive=$native_dir/downloads/mujoco210-linux-x86_64.tar.gz

# Mesa 25.1 removed OSMesa. 25.0.5 contains the CPU-renderer library/headers.
# Names/versions checked against conda-forge's official package metadata.
# libgl-devel is separate: mesalib provides OSMesa, not the GLVND GL link target.
mamba_packages=(python=3.8.20 pip=24.0 wheel=0.43.0
    mesalib=25.0.5 glew=2.2.0 libglvnd=1.7.0 libgl-devel=1.7.0 glfw=3.4
    patchelf=0.17.2 gcc_linux-64=12.4.0 gxx_linux-64=12.4.0 pkg-config)
printf 'Loki server environment plan:\n  work=%s\n  prefix=%s\n  native=%s\n  env_file=%s\n' \
    "$work_dir" "$prefix" "$native_dir" "$env_file"
if ((load_site_module)); then
    printf '  Would load site manager: module load %s\n' "$mamba_module"
fi
mamba_action=create
[[ ! -d $prefix/conda-meta ]] || mamba_action=install
show_cmd "${mamba_exe:-mamba}" "$mamba_action" --yes --prefix "$prefix" --override-channels --channel conda-forge --strict-channel-priority "${mamba_packages[@]}"
printf '  Activate user environment: source activate %q (preserve Slurm CUDA_VISIBLE_DEVICES)\n' "$prefix"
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

node_name=$(hostname -s)
if [[ $node_name == sol-login* && -z ${SLURM_JOB_ID:-} ]]; then
    die 'Do not install packages on Sol login nodes. From the repository run: sbatch submit_setup.sh (CPU job); or use an allocated interactive CPU shell.'
fi
# Save Slurm visibility before loading the site manager; restore even on errors.
original_cvd_set=${CUDA_VISIBLE_DEVICES+x}
original_cvd=${CUDA_VISIBLE_DEVICES-}
restore_cvd() {
    if [[ $original_cvd_set == x ]]; then export CUDA_VISIBLE_DEVICES=$original_cvd
    else unset CUDA_VISIBLE_DEVICES
    fi
}
trap restore_cvd EXIT
if ((load_site_module)); then
    if command -v module >/dev/null 2>&1; then
        run module load "$mamba_module"
    elif [[ -n $mamba_exe && -f $(dirname -- "$mamba_exe")/activate ]]; then
        # Explicit/site mamba installation with its companion activate script.
        export PATH="$(dirname -- "$mamba_exe"):$PATH"
    else
        die 'Site module command unavailable. Run sbatch submit_setup.sh from a Sol shell; use module load mamba/latest there, or supply --mamba-exe /path/to/mamba with a companion activate script.'
    fi
    if ((!mamba_explicit)); then mamba_exe=$(type -P mamba || true); fi
fi
[[ -n $mamba_exe && -x $mamba_exe ]] || die 'Mamba not found after module load mamba/latest; check the ASU module environment.'
[[ -n $(type -P activate || true) ]] || die 'source activate is unavailable after loading Mamba; use the ASU site module in an allocated CPU job.'
mamba_exe=$(absolute "$mamba_exe")
manager_prefix=$(absolute "$(dirname -- "$mamba_exe")/..")
[[ $prefix != "$manager_prefix" ]] || die 'Refusing to install into the manager/base prefix; choose your scratch user environment.'
command -v curl >/dev/null || die 'curl is required for verified HTTPS downloads.'
command -v sha256sum >/dev/null || die 'sha256sum is required.'
if [[ -e $prefix && ! -d $prefix/conda-meta ]]; then
    # Mamba uses the conda-meta on-disk format; no conda command is invoked.
    [[ -d $prefix && -z $(ls -A -- "$prefix") ]] || die "Existing non-environment prefix: $prefix"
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
run "$mamba_exe" "$mamba_action" --yes --prefix "$prefix" --override-channels --channel conda-forge --strict-channel-priority "${mamba_packages[@]}"
# The site's supported activation method; never conda/mamba activate or init.
# shellcheck disable=SC1091
activation_nounset=0
[[ $- != *u* ]] || activation_nounset=1
activation_status=0
set +u
source activate "$prefix" || activation_status=$?
if ((activation_nounset)); then set -u; else set +u; fi
restore_cvd
((activation_status == 0)) || die 'source activate failed; user environment was not activated.'
[[ -n ${CONDA_PREFIX:-} && $(absolute "$CONDA_PREFIX") == "$prefix" ]] || die 'source activate did not select the requested user prefix.'
export PYTHONNOUSERSITE=1
# Keep pip in this environment even if the login shell had custom pip settings.
export PIP_USER=false PIP_CONFIG_FILE=/dev/null
unset PIP_PREFIX PIP_TARGET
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

# Generated activation remains usable after a Slurm wrapper's module purge.
mkdir -p -- "$(dirname -- "$env_file")"
env_tmp=$env_file.partial.$$
{
    printf '# Generated by Loki setup_server_env.sh; source this Bash file.\n'
    printf '# ASU Sol site manager: module load mamba/latest; source activate PREFIX.\n'
    printf '_loki_activate_site_mamba() {\n'
    printf '    local _loki_prefix=%q _loki_mamba=%q _loki_module=%q\n' "$prefix" "$mamba_exe" "$mamba_module"
    cat <<'EOF'
    local _loki_cvd_set=${CUDA_VISIBLE_DEVICES+x} _loki_cvd=${CUDA_VISIBLE_DEVICES-}
    local _loki_status=0 _loki_nounset=0
    [[ $- != *u* ]] || _loki_nounset=1
    # Site/compiler activation hooks may reference optional unset variables.
    set +u
    if command -v module >/dev/null 2>&1; then
        module load "$_loki_module" || _loki_status=$?
    elif [[ -x $_loki_mamba && -f ${_loki_mamba%/*}/activate ]]; then
        export PATH="${_loki_mamba%/*}:$PATH"
    else
        printf 'Loki: site module unavailable; load mamba/latest in the Sol job shell.\n' >&2
        _loki_status=1
    fi
    if ((_loki_status == 0)); then
        if [[ -n $(type -P activate || true) ]]; then
            # shellcheck disable=SC1091
            source activate "$_loki_prefix" || _loki_status=$?
        else
            printf 'Loki: source activate unavailable after loading Mamba.\n' >&2
            _loki_status=1
        fi
    fi
    if [[ $_loki_cvd_set == x ]]; then export CUDA_VISIBLE_DEVICES=$_loki_cvd
    else unset CUDA_VISIBLE_DEVICES
    fi
    if ((_loki_nounset)); then set -u; else set +u; fi
    if ((_loki_status == 0)) && [[ -z ${CONDA_PREFIX:-} || $(readlink -m -- "$CONDA_PREFIX") != "$_loki_prefix" ]]; then
        printf 'Loki: source activate did not select the requested user prefix.\n' >&2
        _loki_status=1
    fi
    return "$_loki_status"
}
if _loki_activate_site_mamba; then
    unset -f _loki_activate_site_mamba
else
    unset -f _loki_activate_site_mamba
    return 1 2>/dev/null || exit 1
fi
EOF
    printf 'export LOKI_WORK_DIR=%q\n' "$work_dir"
    printf 'export LOKI_ENV_PREFIX=%q\n' "$prefix"
    printf 'export LOKI_NATIVE_DIR=%q\n' "$native_dir"
    printf 'export LOKI_ENV_FILE=%q\n' "$env_file"
    printf 'export LOKI_PYTHON=%q\n' "$prefix/bin/python"
    printf 'export LOKI_ENV_MANAGER=mamba\n'
    printf 'export LOKI_MAMBA_MODULE=%q\n' "$mamba_module"
    printf 'export LOKI_MAMBA_EXE=%q\n' "$mamba_exe"
    printf 'export LOKI_ENV_ACTIVATION=%q\n' 'source activate'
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
export PYTHONNOUSERSITE=1
EOF
} > "$env_tmp"
chmod 644 -- "$env_tmp"
mv -- "$env_tmp" "$env_file"
# shellcheck disable=SC1090
source "$env_file"
[[ -x $CC && -x $CXX ]] || die 'Mamba-installed compiler wrappers missing.'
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
        "env_file": os.environ["LOKI_ENV_FILE"], "environment_manager": "mamba",
        "manager_executable": os.environ["LOKI_MAMBA_EXE"],
        "site_module": os.environ["LOKI_MAMBA_MODULE"], "activation": "source activate PREFIX"}
Path(out).parent.mkdir(parents=True, exist_ok=True)
Path(out).write_text(json.dumps(data, indent=2) + "\n")
PY
printf '\nInstalled package metadata and native paths verified.\n'
printf 'First mujoco_py import/build and a simulation check are deferred to an allocated CPU job.\n'
printf 'Activate: source %q --env-file %q\n' "$script_dir/activate_loki_env.sh" "$env_file"
if [[ $env_file != "$prefix/etc/loki/env.sh" ]]; then
    printf 'Custom env-file: export LOKI_ENV_FILE=%q before submitting jobs.\n' "$env_file"
fi
