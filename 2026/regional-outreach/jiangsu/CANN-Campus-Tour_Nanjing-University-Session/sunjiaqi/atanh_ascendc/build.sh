#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# build.sh — build the "atanh" AscendC operator.
#
# Usage:
#   ./build.sh [ASCEND_TOOLKIT_HOME]
#
# The first argument (or $ASCEND_TOOLKIT_HOME, or the CANN default install
# path) is used to source the CANN environment before invoking CMake.
# Requires: CANN toolkit installed, CMake >= 3.13.
# ---------------------------------------------------------------------------
set -euo pipefail

ASCEND_HOME="${1:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"

# Source CANN environment (toolchain, include/lib paths).
if [ -f "${ASCEND_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/set_env.sh"
else
    echo "WARNING: ${ASCEND_HOME}/set_env.sh not found; relying on pre-set environment."
fi

BUILD_DIR="${PROJ_DIR}/build"
mkdir -p "${BUILD_DIR}"

cmake -S "${PROJ_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_TOOLKIT_HOME="${ASCEND_HOME}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "Build finished. Object files are under: ${BUILD_DIR}"
