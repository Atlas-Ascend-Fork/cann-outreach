#!/usr/bin/env bash
# build.sh — build entry point for the atanh AscendC operator.
#
# Steps:
#   1. Locate the CANN toolkit and source its environment.
#   2. Configure the build with CMake.
#   3. Build the host library (op_host) and the AscendC kernel (op_kernel).
#
# Usage:
#   bash build.sh            # build into ./build
#   bash build.sh --clean    # remove the build directory first
#
# Environment variables:
#   ASCEND_HOME       Path to the CANN toolkit
#                     (default: /usr/local/Ascend/ascend-toolkit/latest).
#   ASCENDC_COMPILER  (Optional) Override the AscendC compiler path.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

CLEAN=0
for arg in "$@"; do
    case "${arg}" in
        --clean)
            CLEAN=1
            ;;
        -h|--help)
            echo "Usage: bash build.sh [--clean]"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            echo "Usage: bash build.sh [--clean]" >&2
            exit 2
            ;;
    esac
done

# --- 1. Locate and source the CANN environment ------------------------------
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ ! -d "${ASCEND_HOME}" ]; then
    echo "[ERROR] CANN toolkit not found at: ${ASCEND_HOME}" >&2
    echo "        Set ASCEND_HOME to your CANN install path, e.g.:" >&2
    echo "        export ASCEND_HOME=/path/to/ascend-toolkit/latest" >&2
    exit 1
fi

if [ -f "${ASCEND_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/set_env.sh"
    echo "[OK] Sourced CANN environment from ${ASCEND_HOME}/set_env.sh"
else
    echo "[WARN] set_env.sh not found; continuing without the CANN environment."
fi

# --- 2. Clean (optional) -----------------------------------------------------
if [ "${CLEAN}" -eq 1 ]; then
    echo "[INFO] Removing existing build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
fi

# --- 3. Configure with CMake -------------------------------------------------
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DASCEND_HOME="${ASCEND_HOME}" \
    -DCMAKE_BUILD_TYPE=Release

# --- 4. Build ----------------------------------------------------------------
make -j"$(nproc)"

echo ""
echo "[OK] Build completed."
echo "     Host library : ${BUILD_DIR}/lib/libatanh_host.so"
echo "     Kernel object: ${BUILD_DIR}/kernel/atanh_kernel.o"
