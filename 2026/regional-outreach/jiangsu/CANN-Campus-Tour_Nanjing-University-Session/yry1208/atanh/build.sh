#!/usr/bin/env bash
#
# Build the add_custom custom operator package.
# The script must run on a Linux host with a CANN toolkit installation.
#
set -euo pipefail

trap 'echo "[add_custom] build failed at line ${LINENO}" >&2' ERR

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

SOC_VERSION="${ASCEND_COMPUTE_UNIT:-ascend910b}"
CANN_HOME="${ASCEND_HOME_PATH:-}"
JOBS=""
DO_CLEAN=0

usage() {
    cat <<'EOF'
Usage: bash build.sh [options]

Options:
  --soc <name>         Ascend compute unit to build for.
                       Supported: ascend910b (default), ascend910_93, ascend310b.
  --cann-home <path>   CANN installation directory. Defaults to ASCEND_HOME_PATH,
                       or a standard /usr/local/Ascend location discovered automatically.
  --jobs, -j <n>       Parallel build jobs. Defaults to the nproc value.
  --clean              Remove the build directory before configuring.
  -h, --help           Show this help.

Examples:
  bash build.sh --soc ascend910b
  bash build.sh --soc ascend910_93 --clean -j 8
EOF
}

die() {
    echo "[add_custom] ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            [[ $# -ge 2 ]] || die "--soc requires a value"
            SOC_VERSION="$2"
            shift 2
            ;;
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --cann-home)
            [[ $# -ge 2 ]] || die "--cann-home requires a value"
            CANN_HOME="$2"
            shift 2
            ;;
        --cann-home=*)
            CANN_HOME="${1#*=}"
            shift
            ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        --clean)
            DO_CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (use --help for usage)"
            ;;
    esac
done

case "${SOC_VERSION}" in
    ascend910b|ascend910_93|ascend310b)
        ;;
    *)
        die "unsupported --soc '${SOC_VERSION}'. Supported: ascend910b, ascend910_93, ascend310b"
        ;;
esac

if [[ -n "${JOBS}" ]] && ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    die "--jobs must be a positive integer"
fi

if [[ -z "${CANN_HOME}" ]]; then
    candidates=(
        "${HOME}/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/cann"
        "/usr/local/Ascend/latest"
    )
    for candidate in "${candidates[@]}"; do
        if [[ -d "${candidate}/compiler/tikcpp/ascendc_kernel_cmake" ]]; then
            CANN_HOME="${candidate}"
            break
        fi
    done
fi

[[ -n "${CANN_HOME}" ]] || die "CANN was not found. Set ASCEND_HOME_PATH or pass --cann-home."
[[ -d "${CANN_HOME}" ]] || die "CANN path does not exist: ${CANN_HOME}"

# Some CANN versions use bin/setenv.bash and newer ones use set_env.sh.
if [[ -f "${CANN_HOME}/bin/setenv.bash" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/bin/setenv.bash"
    set -u
elif [[ -f "${CANN_HOME}/set_env.sh" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/set_env.sh"
    set -u
elif [[ -f "${CANN_HOME}/bin/set_env.sh" ]]; then
    set +u
    # shellcheck disable=SC1090
    source "${CANN_HOME}/bin/set_env.sh"
    set -u
else
    echo "[add_custom] WARNING: no CANN environment setup script found under ${CANN_HOME}" >&2
fi

export ASCEND_HOME_PATH="${CANN_HOME}"
ASCENDC_CMAKE_DIR="${CANN_HOME}/compiler/tikcpp/ascendc_kernel_cmake"
[[ -d "${ASCENDC_CMAKE_DIR}" ]] || die "Ascend C CMake package not found: ${ASCENDC_CMAKE_DIR}"
export CMAKE_PREFIX_PATH="${ASCENDC_CMAKE_DIR}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"

command -v cmake >/dev/null 2>&1 || die "cmake is not installed or not in PATH"

# CMake 3.16 or newer is required by the ASC CMake package and this project.
CMAKE_VERSION="$(cmake --version | awk 'NR == 1 {print $3}')"
CMAKE_MAJOR="${CMAKE_VERSION%%.*}"
CMAKE_REST="${CMAKE_VERSION#*.}"
CMAKE_MINOR="${CMAKE_REST%%.*}"
if (( CMAKE_MAJOR < 3 || (CMAKE_MAJOR == 3 && CMAKE_MINOR < 16) )); then
    die "cmake >= 3.16 is required, found ${CMAKE_VERSION}"
fi

if [[ -z "${JOBS}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS="$(nproc)"
    else
        JOBS=4
    fi
fi

PYTHON_BIN="${ASCEND_PYTHON_EXECUTABLE:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    for candidate in python3 python; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            PYTHON_BIN="${candidate}"
            break
        fi
    done
fi
[[ -n "${PYTHON_BIN}" ]] || die "Python 3 is required by the CANN code generator"

if (( DO_CLEAN )); then
    # BUILD_DIR is a fixed, resolved path below the project root. Refuse any
    # unexpected value before deleting anything.
    [[ "${BUILD_DIR}" == "${SCRIPT_DIR}/build" ]] || die "refusing to clean unexpected path: ${BUILD_DIR}"
    [[ "${BUILD_DIR}" != "/" ]] || die "refusing to clean /"
    rm -rf -- "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"

echo "[add_custom] project      : ${SCRIPT_DIR}"
echo "[add_custom] CANN         : ${CANN_HOME}"
echo "[add_custom] compute unit : ${SOC_VERSION}"
echo "[add_custom] build dir    : ${BUILD_DIR}"
echo "[add_custom] jobs         : ${JOBS}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_HOME}" \
    -DASCEND_PYTHON_EXECUTABLE="${PYTHON_BIN}"

cmake --build "${BUILD_DIR}" --target binary package --parallel "${JOBS}"

shopt -s nullglob
packages=("${BUILD_DIR}"/custom_opp_*.run)
shopt -u nullglob

if (( ${#packages[@]} == 0 )); then
    die "build finished but no custom_opp_*.run package was found under ${BUILD_DIR}"
fi

echo
echo "[add_custom] build succeeded"
for package in "${packages[@]}"; do
    echo "[add_custom] package: ${package}"
done
