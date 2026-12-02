#!/usr/bin/env bash
#
# Public build entry for the Gcd123 Ascend C operator.
#
# Usage:
#   bash build.sh [--soc ascend910b] [--jobs 8] [--build-dir DIR] [--clean]
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SOC_VERSION="${SOC_VERSION:-ascend910b}"
JOBS="${GCD123_JOBS:-}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
DO_CLEAN=0

usage() {
    cat <<'EOF'
Usage: bash build.sh [options]

Options:
  --soc <soc>         Target SoC, default: ascend910b (or $SOC_VERSION)
  --jobs <n>          Parallel build jobs (or $GCD123_JOBS, default: nproc)
  --build-dir <dir>   Build directory, default: <project>/build
  --clean             Remove the build directory before configuring
  -h, --help          Show this help

Environment:
  ASCEND_HOME_PATH    CANN toolkit root.  If unset, common install paths are
                      tried and set_env.sh is sourced automatically.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            [[ $# -ge 2 ]] || { echo "error: --soc requires a value" >&2; exit 2; }
            SOC_VERSION="$2"
            shift 2
            ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "error: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"
            shift 2
            ;;
        --build-dir)
            [[ $# -ge 2 ]] || { echo "error: --build-dir requires a value" >&2; exit 2; }
            BUILD_DIR="$2"
            shift 2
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
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "$SOC_VERSION" =~ ^[A-Za-z0-9_]+$ ]]; then
    echo "error: invalid SoC version: $SOC_VERSION" >&2
    exit 2
fi

if [[ -z "$JOBS" ]]; then
    JOBS="$(nproc 2>/dev/null || echo 4)"
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --jobs must be a positive integer" >&2
    exit 2
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "error: cmake was not found in PATH" >&2
    exit 1
fi

ROOT_REAL="$(realpath -m "$ROOT_DIR")"
BUILD_REAL="$(realpath -m "$BUILD_DIR")"
if [[ "$BUILD_REAL" == "$ROOT_REAL" || "$BUILD_REAL" != "$ROOT_REAL"/* ]]; then
    echo "error: build directory must be a subdirectory of the project: $BUILD_REAL" >&2
    exit 2
fi

if [[ "$DO_CLEAN" -eq 1 ]]; then
    echo "Removing build directory: $BUILD_REAL"
    rm -rf -- "$BUILD_REAL"
fi

mkdir -p "$BUILD_REAL"
BUILD_DIR="$(cd "$BUILD_REAL" && pwd -P)"

export PYTHONDONTWRITEBYTECODE=1
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DSOC_VERSION="$SOC_VERSION" \
    -DGCD123_JOBS="$JOBS"
cmake --build "$BUILD_DIR" --target package --parallel "$JOBS"

echo
echo "Build finished."
echo "Run package directory: $BUILD_DIR/operator_workspace/package"
