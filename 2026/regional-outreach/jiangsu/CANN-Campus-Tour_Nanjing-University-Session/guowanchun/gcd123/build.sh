#!/bin/bash
# build.sh —— Gcd123 算子构建入口
# 用法:
#   bash build.sh                                  # 默认 SocVersion=Ascend910B1
#   bash build.sh Ascend310P3                      # 指定 SoC 版本
# 环境变量:
#   ASCEND_HOME_PATH  CANN Toolkit 安装路径（默认 /usr/local/Ascend/ascend-toolkit/latest）
#   SOC_VERSION       芯片版本（可由第一个位置参数指定）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
SOC_VERSION="${1:-${SOC_VERSION:-Ascend910B1}}"
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN Toolkit: ${ASCEND_HOME_PATH}"
    echo "        请先 source CANN 环境或通过 ASCEND_HOME_PATH 指定安装路径"
    exit 1
fi

# 加载 CANN 环境变量
if [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
elif [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

echo "==================== Gcd123 构建开始 ===================="
echo "SOC_VERSION     = ${SOC_VERSION}"
echo "ASCEND_HOME_PATH= ${ASCEND_HOME_PATH}"

cmake -B "${BUILD_DIR}" \
    -S "${SCRIPT_DIR}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" -j8

echo "==================== Gcd123 构建完成 ===================="
echo "产物目录: ${BUILD_DIR}"
