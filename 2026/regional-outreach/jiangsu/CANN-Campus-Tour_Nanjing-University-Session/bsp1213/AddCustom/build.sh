#!/bin/bash
# AddCustom 算子工程编译入口脚本
# 用法: bash build.sh
# 前置条件: 已source CANN包环境变量, 例如:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build_out"

# 检查CANN环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未检测到 ASCEND_HOME_PATH 环境变量, 请先执行:"
    echo "        source <CANN安装路径>/set_env.sh"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 可选: 通过 -DASCEND_SOC_SERIES 指定处理器系列, 默认 ascend910b
# 例如: bash build.sh -DASCEND_SOC_SERIES=ascend910b
CMAKE_ARGS=""
for arg in "$@"; do
    CMAKE_ARGS="${CMAKE_ARGS} ${arg}"
done

# 清理并创建构建目录(仅清理本脚本的构建产物)
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

echo "[INFO] 开始配置工程..."
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" ${CMAKE_ARGS}

echo "[INFO] 开始编译工程..."
cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "[INFO] 编译完成, 产物位于: ${BUILD_DIR}"
echo "[INFO] 算子安装包: ${BUILD_DIR}/custom_opp_*.run"
