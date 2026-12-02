#!/bin/bash
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="${SOC_VERSION:-ascend910b}"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    fi
fi

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN toolkit not found. Please install CANN and source set_env.sh first."
    exit 1
fi
export ASCEND_HOME_PATH

echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[INFO] SOC_VERSION      = ${SOC_VERSION}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "[INFO] build finished, artifacts:"
find "${BUILD_DIR}" \( -name "libadd_custom.so" -o -name "*.o" \) -print | while read -r f; do
    echo "  ${f}"
done
