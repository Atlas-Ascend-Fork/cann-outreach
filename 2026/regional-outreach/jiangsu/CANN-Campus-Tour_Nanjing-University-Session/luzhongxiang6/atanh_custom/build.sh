#!/bin/bash
# atanh 自定义算子构建脚本
# 用法: bash build.sh [CANN安装目录]
# 默认 CANN 安装目录: /usr/local/Ascend/ascend-toolkit/latest

set -e

CANN_HOME="${1:-/usr/local/Ascend/ascend-toolkit/latest}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 校验 CANN 环境
if [ ! -d "${CANN_HOME}" ]; then
    echo "[ERROR] CANN 目录不存在: ${CANN_HOME}"
    echo "        请传入实际安装路径, 例如: bash build.sh /usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

# 加载 CANN 环境变量 (setenv.bash 提供 ASCEND_HOME_PATH 等)
if [ -f "${CANN_HOME}/setenv.bash" ]; then
    source "${CANN_HOME}/setenv.bash"
else
    export ASCEND_HOME_PATH="${CANN_HOME}"
fi

echo "[INFO] CANN_HOME    = ${CANN_HOME}"
echo "[INFO] BUILD_DIR    = ${BUILD_DIR}"

# 配置 + 编译
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "[INFO] CMake configure ..."
cmake .. -DCMAKE_BUILD_TYPE=Release

echo "[INFO] Building ..."
make -j"$(nproc)"

echo "[INFO] 构建完成, 产物位于: ${BUILD_DIR}"
