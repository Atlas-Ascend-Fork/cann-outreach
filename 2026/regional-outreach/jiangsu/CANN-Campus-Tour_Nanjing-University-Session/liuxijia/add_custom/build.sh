#!/usr/bin/env bash
# =============================================================================
# build.sh - build entry point for the add_custom CANN custom operator.
#
# Usage:
#   ./build.sh                # build into ./build
#   ./build.sh -o <out>       # build into <out>
#
# Steps:
#   1. source the CANN environment (set_env.bash)
#   2. configure + build the host tiling and the device kernel via CMake
#
# The CANN toolkit location can be overridden with the ASCEND_HOME variable.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ---------------------------------------------------------------------------
# 1. Locate + source the CANN environment.
# ---------------------------------------------------------------------------
ASCEND_HOME="${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [[ ! -f "${ASCEND_HOME}/set_env.bash" && -d "/usr/local/Ascend/ascend-toolkit/latest" ]]; then
    ASCEND_HOME="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [[ -f "${ASCEND_HOME}/set_env.bash" ]]; then
    echo "[build] sourcing CANN env: ${ASCEND_HOME}/set_env.bash"
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/set_env.bash"
else
    echo "[build][WARN] ${ASCEND_HOME}/set_env.bash not found; assuming the CANN env is already set."
fi

# ---------------------------------------------------------------------------
# 2. Build (cmake configure + build).
# ---------------------------------------------------------------------------
BUILD_DIR="${SCRIPT_DIR}/build"
if [[ "${1:-}" == "-o" && -n "${2:-}" ]]; then
    BUILD_DIR="${SCRIPT_DIR}/${2}"
fi

JOBS="$(nproc 2>/dev/null || echo 4)"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_HOME="${ASCEND_HOME}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "[build] add_custom operator built into: ${BUILD_DIR}"
