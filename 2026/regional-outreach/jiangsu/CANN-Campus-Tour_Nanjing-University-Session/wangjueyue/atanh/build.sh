#!/bin/bash
# atanh 自定义算子构建入口
# 用法：bash build.sh
# 可选环境变量：ASCEND_HOME_PATH（CANN 包路径），默认 /usr/local/Ascend/ascend-toolkit/latest
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN package not found at ${ASCEND_HOME_PATH}"
    echo "        Please source the CANN environment first, e.g.:"
    echo "        source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 加载 CANN 环境变量
if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

echo "[INFO] CANN package path: ${ASCEND_HOME_PATH}"
echo "[INFO] Build directory:   ${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

cmake --build "${BUILD_DIR}" -j8

echo "[INFO] Build finished. Outputs are under ${BUILD_DIR}"
