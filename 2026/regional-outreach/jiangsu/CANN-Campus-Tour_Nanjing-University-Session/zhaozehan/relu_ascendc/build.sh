#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_ROOT}/build"

if [ -z "${ASCEND_CANN_INSTALL_PATH}" ]; then
    echo "[ERROR] ASCEND_CANN_INSTALL_PATH is not set."
    echo "Please source CANN env script first, e.g.:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if [ -z "${ASCEND_CHIP_VERSION}" ]; then
    ASCEND_CHIP_VERSION="ascend910b"
    echo "[WARN] ASCEND_CHIP_VERSION not set, default to: ${ASCEND_CHIP_VERSION}"
fi

echo "[INFO] Project root:        ${PROJECT_ROOT}"
echo "[INFO] Build dir:          ${BUILD_DIR}"
echo "[INFO] CANN install path:  ${ASCEND_CANN_INSTALL_PATH}"
echo "[INFO] Chip version:        ${ASCEND_CHIP_VERSION}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. \
    -DASCEND_CANN_INSTALL_PATH="${ASCEND_CANN_INSTALL_PATH}" \
    -DASCEND_CHIP_VERSION="${ASCEND_CHIP_VERSION}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build . --parallel "$(nproc)"

echo "[INFO] Build finished."
echo "[INFO] Output artifacts are under: ${BUILD_DIR}"