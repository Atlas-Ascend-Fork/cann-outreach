#!/bin/bash
# ---------------------------------------------------------------------------
# build.sh - build entry for the AddCustom Ascend C custom operator.
#
# Usage:
#   ./build.sh          # clean + build (kernel + host)
#   ./build.sh clean    # remove the build directory only
#
# Environment:
#   ASCEND_HOME_PATH - path to the CANN toolkit
#                      (default: /usr/local/Ascend/ascend-toolkit/latest)
# ---------------------------------------------------------------------------

set -e

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
export ASCEND_HOME_PATH
export PATH="${ASCEND_HOME_PATH}/bin:${PATH}"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="Release"

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
clean() {
    rm -rf "${BUILD_DIR}"
    echo "[build] removed ${BUILD_DIR}"
}

build() {
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake "${SCRIPT_DIR}" \
        -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
        -DASCEND_PATH="${ASCEND_HOME_PATH}"
    make -j"$(nproc)"
    echo "[build] done."
    echo "[build]   kernel obj : ${BUILD_DIR}/op_kernel/add_custom.o"
    echo "[build]   host lib   : ${BUILD_DIR}/op_host/libadd_custom_host.so"
}

case "$1" in
    clean)
        clean
        exit 0
        ;;
    "")
        clean
        build
        ;;
    *)
        echo "usage: $0 [clean]"
        exit 1
        ;;
esac
