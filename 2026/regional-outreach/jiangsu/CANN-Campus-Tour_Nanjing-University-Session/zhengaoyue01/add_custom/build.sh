#!/usr/bin/env bash
# =============================================================================
# build.sh — build entry for the add_custom Ascend C operator.
#
# Prerequisites (on a Linux machine with CANN installed):
#   export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest   # or ASCEND_HOME
#
# Usage:
#   sh build.sh
#
# Produces (under ./output):
#   output/op_host/libadd_custom_host.so   (host tiling + GE registration)
#   output/op_kernel/add_custom            (Ascend C kernel object)
#
# Optional environment overrides:
#   ASCENDC_BOARD   target board (default: ascend910b)
#   BUILD_DIR       CMake build directory (default: build)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

# --- 1. CANN environment ----------------------------------------------------
: "${CANN_ROOT:=${ASCEND_HOME:-}}"
if [[ -z "${CANN_ROOT}" ]]; then
    echo "[build] ERROR: CANN_ROOT (or ASCEND_HOME) is not set." >&2
    echo "[build]         export CANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest" >&2
    exit 1
fi
if [[ -f "${CANN_ROOT}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN_ROOT}/set_env.sh"
fi

BOARD="${ASCENDC_BOARD:-ascend910b}"
BUILD_DIR="${BUILD_DIR:-build}"

echo "[build] CANN_ROOT = ${CANN_ROOT}"
echo "[build] board     = ${BOARD}"

# --- 2. Configure & build ---------------------------------------------------
cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCANN_ROOT="${CANN_ROOT}" \
    -DASCENDC_BOARD="${BOARD}"

cmake --build "${BUILD_DIR}" --config Release -j"$(nproc)"

echo "[build] done. Artifacts:"
echo "  ${PWD}/output/op_host/libadd_custom_host.so"
echo "  ${PWD}/output/op_kernel/add_custom"
