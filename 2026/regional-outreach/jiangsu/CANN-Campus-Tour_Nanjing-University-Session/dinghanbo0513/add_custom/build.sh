#!/usr/bin/env bash
#
# Build entry for the add_custom Ascend C operator project.
# This script only builds; it never installs or runs the generated package.
#
set -eo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
SOC_VERSION="ascend910b"
JOBS="$(nproc 2>/dev/null || echo 8)"
CLEAN=0

usage() {
    cat <<'EOF'
Usage: ./build.sh [options]

Options:
  -s, --soc <soc>    Target SoC (default: ascend910b)
  -j, --jobs <n>     Parallel build jobs (default: nproc)
  -c, --clean        Remove the build directory before configuring
  -h, --help         Show this help

Environment:
  ASCEND_HOME_PATH   CANN toolkit path. If unset, common install paths are tried:
                     $HOME/Ascend/ascend-toolkit/latest
                     /usr/local/Ascend/ascend-toolkit/latest
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--soc)
            [[ $# -ge 2 ]] || { echo "ERROR: --soc requires a value" >&2; exit 2; }
            SOC_VERSION="$2"
            shift 2
            ;;
        -j|--jobs)
            [[ $# -ge 2 ]] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        -c|--clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unexpected argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$SOC_VERSION" != "ascend910b" ]]; then
    echo "ERROR: this project is pinned to ascend910b." >&2
    echo "       Update AddConfig(...) in op_host/add_custom.cpp and this" >&2
    echo "       whitelist before targeting $SOC_VERSION." >&2
    exit 2
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "ERROR: cmake was not found in PATH." >&2
    echo "       Install CMake >= 3.16 and source the CANN environment." >&2
    exit 1
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for candidate in \
        "${HOME}/Ascend/ascend-toolkit/latest" \
        "/usr/local/Ascend/ascend-toolkit/latest"; do
        if [[ -f "${candidate}/bin/setenv.bash" ]]; then
            export ASCEND_HOME_PATH="${candidate}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -d "${ASCEND_HOME_PATH}" ]]; then
    echo "ERROR: CANN toolkit not found. Set ASCEND_HOME_PATH first." >&2
    exit 1
fi

if [[ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1090
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
elif [[ -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    # shellcheck disable=SC1090
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

export CMAKE_PREFIX_PATH="${ASCEND_HOME_PATH}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"

if [[ "$CLEAN" -eq 1 ]]; then
    rm -rf "$BUILD_DIR"
fi

echo "Project    : $ROOT_DIR"
echo "CANN       : $ASCEND_HOME_PATH"
echo "SoC        : $SOC_VERSION"
echo "Build dir  : $BUILD_DIR"
echo "Jobs       : $JOBS"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_COMPUTE_UNIT="$SOC_VERSION"

cmake --build "$BUILD_DIR" --target binary package -j "$JOBS"

PACKAGE_PATH="$(find "$BUILD_DIR" -maxdepth 4 -name 'customize_*.run' -print -quit 2>/dev/null || true)"
if [[ -n "$PACKAGE_PATH" ]]; then
    echo "Build succeeded: $PACKAGE_PATH"
else
    echo "Build finished. Check the build/ directory for the generated package."
fi
