#!/bin/bash
# =============================================================================
# build.sh - build entry for the gcd123 AscendC custom operator
#
# Prerequisites (Linux machine with the CANN toolkit installed):
#   export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
#   source ${ASCEND_TOOLKIT_HOME}/bin/setenv.bash
#
# Usage:
#   ./build.sh                      # build (default SoC: ascend910b1)
#   ./build.sh ascend310p3          # build for a specific SoC
#   ./build.sh ascend910b1 --deploy # build and install into CANN opp/vendors
#
# Output:
#   build/output/packages/vendors/gcd123/   (installable op package tree)
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_TYPE="Release"
SOC_VERSION="ascend910b1"
DEPLOY=0

for arg in "$@"; do
    case "${arg}" in
        --deploy) DEPLOY=1 ;;
        *) SOC_VERSION="${arg}" ;;
    esac
done

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME is not set."
    echo "Source the CANN environment first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash"
    exit 1
fi

BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

echo "=== gcd123 build ==="
echo "  SoC     : ${SOC_VERSION}"
echo "  Toolkit : ${ASCEND_TOOLKIT_HOME}"
echo "  Build   : ${BUILD_DIR}"
echo ""

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_TOOLKIT_HOME}" \
    -DSOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" --target install -j"$(nproc)"

PKG_DIR="${BUILD_DIR}/output/packages/vendors/gcd123"
echo ""
echo "=== build finished ==="
echo "Package tree : ${PKG_DIR}"

if [ "${DEPLOY}" -eq 1 ]; then
    DEST="${ASCEND_TOOLKIT_HOME}/opp/vendors/gcd123"
    echo "Deploying to ${DEST} ..."
    mkdir -p "$(dirname "${DEST}")"
    rm -rf "${DEST}"
    cp -r "${PKG_DIR}" "${DEST}"
    echo "Deployed. The operator is now available as 'gcd123'."
else
    echo "To install manually, copy the package into the CANN opp dir:"
    echo "  cp -r ${PKG_DIR} ${ASCEND_TOOLKIT_HOME}/opp/vendors/"
fi
