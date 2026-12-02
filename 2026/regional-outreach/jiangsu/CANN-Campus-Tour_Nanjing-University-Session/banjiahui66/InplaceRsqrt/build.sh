#!/usr/bin/env bash
# ===========================================================================
# InplaceRsqrt - build entry point.
#
# Builds:
#   build/op_host/libinplace_rsqrt_host.so   (host tiling library)
#   build/op_kernel/InplaceRsqrt.o           (AscendC kernel object)
#
# Usage:
#   ./build.sh                          # default SoC: ascend910b
#   SOC_VERSION=ascend310p ./build.sh   # target a different SoC
#
# Requirements:
#   - CANN toolkit installed; its env is sourced from $ASCEND_HOME/set_env.sh
#     (falls back to $ASCEND_HOME_PATH, then the default install path).
#   - cmake >= 3.13, a C++17 host compiler.
# ===========================================================================
set -euo pipefail

cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# 1. Locate and source the CANN environment
# ---------------------------------------------------------------------------
ASCEND_HOME="${ASCEND_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
if [ -f "${ASCEND_HOME}/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME}/set_env.sh"
    echo "[build] sourced CANN env from ${ASCEND_HOME}/set_env.sh"
else
    echo "[build] WARNING: ${ASCEND_HOME}/set_env.sh not found - continuing without it"
fi

# ---------------------------------------------------------------------------
# 2. Configure + build
# ---------------------------------------------------------------------------
SOC="${SOC_VERSION:-ascend910b}"
BUILD_DIR="build"
JOBS="$(nproc 2>/dev/null || echo 4)"

echo "[build] SOC_VERSION = ${SOC}"
cmake -S . -B "${BUILD_DIR}" -DSOC_VERSION="${SOC}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "[build] Done."
echo "[build] Kernel object   : ${BUILD_DIR}/op_kernel/InplaceRsqrt.o"
echo "[build] Host tiling lib : ${BUILD_DIR}/op_host/libinplace_rsqrt_host.so"
