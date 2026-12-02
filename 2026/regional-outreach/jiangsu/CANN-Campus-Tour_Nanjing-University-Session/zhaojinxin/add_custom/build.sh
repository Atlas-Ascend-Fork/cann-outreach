#!/bin/bash
# ============================================================
# add_custom operator - build entry
#
# Usage:   ./build.sh
# Prereq:  CANN (ascend-toolkit) installed and sourced, e.g.
#              source /usr/local/Ascend/ascend-toolkit/set_env.sh
#
# What it does:
#   1. Checks the CANN environment (ASCEND_HOME_PATH).
#   2. Configures & builds with CMake:
#        - op_host  -> libtiling_add_custom.so  (host tiling plugin, g++)
#        - op_kernel-> add_custom.so            (device kernel, Ascend C compiler)
#   3. Packages everything into the standard op package layout:
#        op_package/op/op_def/add_custom.json
#        op_package/op/op_host/libtiling_add_custom.so
#        op_package/op/op_kernel/add_custom.so
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PACKAGE_DIR="${SCRIPT_DIR}/op_package"

# --- 1. Check CANN environment -----------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH is not set."
    echo "Please source the CANN environment first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi
echo "[INFO] Using CANN at: ${ASCEND_HOME_PATH}"

# --- 2. Clean previous build / package artifacts ------------------
rm -rf "${BUILD_DIR}" "${PACKAGE_DIR}"
mkdir -p "${BUILD_DIR}"

# --- 3. Configure & build (host tiling + device kernel) -----------
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j

# --- 4. Package into the standard op package layout ---------------
mkdir -p "${PACKAGE_DIR}/op/op_def" \
         "${PACKAGE_DIR}/op/op_host" \
         "${PACKAGE_DIR}/op/op_kernel"

# op_def
cp "${SCRIPT_DIR}/op_host/op_def/add_custom.json" "${PACKAGE_DIR}/op/op_def/"

# tiling .so (built by op_host)
cp "${BUILD_DIR}/op_host/libtiling_add_custom.so" "${PACKAGE_DIR}/op/op_host/"

# kernel .so (built by op_kernel)
cp "${BUILD_DIR}/op_kernel/add_custom.so" "${PACKAGE_DIR}/op/op_kernel/"

echo "[INFO] Build & package finished."
echo "[INFO] Op package: ${PACKAGE_DIR}"
echo "[INFO] To enable the operator, set:"
echo "       export ASCEND_CUSTOM_OPP_PATH=${PACKAGE_DIR}"
