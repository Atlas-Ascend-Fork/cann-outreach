#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh [SOC_VERSION]
#   例如: bash build.sh Ascend910B1
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SOC_VERSION="${1:-${SOC_VERSION:-Ascend910B1}}"
ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ ! -d "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    echo "[ERROR] CANN 软件包不存在: ${ASCEND_CANN_PACKAGE_PATH}"
    echo "        请通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定实际安装路径。"
    exit 1
fi

# 加载 CANN 环境变量
if [ -f "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh" ]; then
    source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
fi

echo "[INFO] SOC_VERSION     = ${SOC_VERSION}"
echo "[INFO] CANN package    = ${ASCEND_CANN_PACKAGE_PATH}"

BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"

cmake --build "${BUILD_DIR}" -j8

echo "[INFO] 构建完成，产物位于 ${BUILD_DIR}"
