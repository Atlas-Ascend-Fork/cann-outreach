#!/bin/bash
# gcd123 算子构建入口
# 用法: bash build.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 检测 CANN 包路径
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 包路径: ${ASCEND_HOME_PATH}"
    echo "请先安装 CANN Toolkit 并 source 环境，例如:"
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

# 加载 CANN 环境变量
if [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
fi

echo "[INFO] CANN 路径: ${ASCEND_HOME_PATH}"
echo "[INFO] 开始配置与编译..."

rm -rf "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
cmake --build "${BUILD_DIR}" -j8

echo "[INFO] 构建完成，产物位于: ${BUILD_DIR}"
