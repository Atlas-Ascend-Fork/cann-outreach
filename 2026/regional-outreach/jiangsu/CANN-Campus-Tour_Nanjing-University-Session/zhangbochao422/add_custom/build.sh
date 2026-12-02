#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# add_custom operator - build entry point.
#
# Usage:
#   ./build.sh [SOC_VERSION] [BUILD_TYPE]
#     SOC_VERSION : target SoC, e.g. Ascend310P3 / Ascend910B1 (optional)
#     BUILD_TYPE  : Release (default) or Debug
#
# The CANN environment must be loaded beforehand:
#   source $ASCEND_HOME_HOME/set_env.bash
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SOC_VERSION="${1:-${SOC_VERSION:-}}"
BUILD_TYPE="${2:-Release}"
BUILD_DIR="${SCRIPT_DIR}/build"

# Locate the CANN toolkit.
if [[ -z "${CANN_CTK_HOME:-}" && -n "${ASCEND_HOME:-}" ]]; then
    export CANN_CTK_HOME="${ASCEND_HOME}"
fi
if [[ -z "${CANN_CTK_HOME:-}" ]]; then
    echo "[build.sh] ERROR: CANN_CTK_HOME (or ASCEND_HOME) is not set." >&2
    echo "[build.sh] Source the CANN env first: source \$ASCEND_HOME_HOME/set_env.bash" >&2
    exit 1
fi

echo "[build.sh] CANN_CTK_HOME = ${CANN_CTK_HOME}"
echo "[build.sh] SOC_VERSION   = ${SOC_VERSION:-<auto>}"
echo "[build.sh] BUILD_TYPE    = ${BUILD_TYPE}"

CMAKE_ARGS=(
    -B "${BUILD_DIR}"
    -S "${SCRIPT_DIR}"
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
    -DCANN_CTK_HOME="${CANN_CTK_HOME}"
)
if [[ -n "${SOC_VERSION}" ]]; then
    CMAKE_ARGS+=("-DSOC_VERSION=${SOC_VERSION}")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"

echo "[build.sh] Build finished. Outputs are under: ${BUILD_DIR}"
