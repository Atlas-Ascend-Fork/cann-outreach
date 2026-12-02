#!/usr/bin/env bash
# ============================================================================
# Build entry for the add_custom Ascend C operator.
#
# Prerequisites:
#   * CANN with the ASC CMake package installed (source set_env.sh first)
#   * CMake >= 3.16, GNU Make/Ninja, a C++17 host compiler
#
# Examples:
#   ./build.sh
#   ./build.sh --soc ascend910b
#   ./build.sh --soc ascend910b,ascend910_93 --jobs 16
#   ./build.sh --clean
#
# The script builds the operator package but does not install it.  The
# generated custom_opp_*.run is printed at the end.
# ============================================================================

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

VENDOR="customize"
SOC=""
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"
CLEAN=0

usage() {
    cat <<'EOF'
Usage: ./build.sh [options]

Options:
  --soc SOC        Comma/space-separated target SoC list
                   (default: CMakeLists.txt value)
  --vendor NAME    Custom operator vendor/package name (default: customize)
  --jobs N         Parallel build jobs (default: number of online CPUs)
  --clean          Remove the build directory before configuring
  -h, --help       Show this help

Examples:
  ./build.sh --soc ascend910b
  ./build.sh --soc ascend910b,ascend910_93 --jobs 16
  ./build.sh --clean --vendor customize
EOF
}

die() {
    echo "[build] ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            [[ $# -ge 2 ]] || die "--soc requires a value"
            SOC="$2"
            shift 2
            ;;
        --soc=*)
            SOC="${1#*=}"
            shift
            ;;
        --vendor)
            [[ $# -ge 2 ]] || die "--vendor requires a value"
            VENDOR="$2"
            shift 2
            ;;
        --vendor=*)
            VENDOR="${1#*=}"
            shift
            ;;
        --jobs)
            [[ $# -ge 2 ]] || die "--jobs requires a value"
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            die "unknown option: $1"
            ;;
    esac
done

[[ "${JOBS}" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer"
[[ "${VENDOR}" =~ ^[A-Za-z0-9_]+$ ]] || die "--vendor may contain only letters, digits and '_'"
if [[ -n "${SOC}" ]]; then
    SOC="${SOC//,/ }"
    [[ "${SOC}" =~ ^[A-Za-z0-9_ ]+$ ]] || die "invalid --soc value: ${SOC}"
fi

# ---------------------------------------------------------------------------
# Load the CANN environment if the caller has not done so already.
# ---------------------------------------------------------------------------
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_script in \
        "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
        "/usr/local/Ascend/cann/set_env.sh" \
        "${HOME}/Ascend/ascend-toolkit/set_env.sh" \
        "${HOME}/Ascend/cann/set_env.sh"; do
        if [[ -f "${env_script}" ]]; then
            echo "[build] sourcing ${env_script}"
            set +u
            # shellcheck disable=SC1090
            source "${env_script}"
            set -u
            break
        fi
    done
fi

[[ -n "${ASCEND_HOME_PATH:-}" ]] || \
    die "CANN environment not found. Run 'source <CANN>/set_env.sh' first."
command -v cmake >/dev/null 2>&1 || die "cmake not found in PATH"

echo "[build] ROOT_DIR     : ${ROOT_DIR}"
echo "[build] ASCEND_HOME  : ${ASCEND_HOME_PATH}"
echo "[build] package name : ${VENDOR}"
echo "[build] build dir    : ${BUILD_DIR}"

if [[ "${CLEAN}" -eq 1 && -d "${BUILD_DIR}" ]]; then
    echo "[build] removing ${BUILD_DIR}"
    rm -rf -- "${BUILD_DIR}"
fi

CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE=Release
    "-Dpackage_name=${VENDOR}"
)
if [[ -n "${SOC}" ]]; then
    CMAKE_ARGS+=("-DASCEND_COMPUTE_UNIT=${SOC}")
fi

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${CMAKE_ARGS[@]}"

# "binary" compiles the kernel binaries; "package" creates the .run package.
cmake --build "${BUILD_DIR}" --target binary --parallel "${JOBS}"
cmake --build "${BUILD_DIR}" --target package --parallel "${JOBS}"

RUN_PACKAGE="$(find "${BUILD_DIR}" -maxdepth 3 -type f -name 'custom_opp_*.run' -print -quit 2>/dev/null || true)"
if [[ -z "${RUN_PACKAGE}" ]]; then
    echo "[build] WARNING: build completed but custom_opp_*.run was not found." >&2
    echo "[build] Check ${BUILD_DIR} for the package artifact." >&2
else
    echo "[build] package: ${RUN_PACKAGE}"
    ls -lh "${RUN_PACKAGE}"
    echo "[build] install with: ${RUN_PACKAGE}"
fi

echo "[build] done"
