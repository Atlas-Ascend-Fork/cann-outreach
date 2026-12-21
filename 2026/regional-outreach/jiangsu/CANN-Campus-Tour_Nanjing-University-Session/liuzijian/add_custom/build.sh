#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
INSTALL_DIR="${SCRIPT_DIR}/install"

if [ -z "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "ERROR: ASCEND_TOOLKIT_HOME 未设置，请先 source CANN 环境变量脚本"
    echo "  示例: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}"

cd "${BUILD_DIR}"
cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"

cp -r "${BUILD_DIR}"/* "${INSTALL_DIR}/"
echo "Build complete. Output: ${INSTALL_DIR}"