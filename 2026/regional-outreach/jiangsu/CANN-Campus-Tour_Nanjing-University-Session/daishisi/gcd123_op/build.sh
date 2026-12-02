#!/bin/bash
# build.sh — gcd123 算子构建入口
# 用法: bash build.sh [输出目录（默认 ./build）]
# 依赖: 已安装 CANN Toolkit（默认 /usr/local/Ascend/ascend-toolkit/latest）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:-${SCRIPT_DIR}/build}"

# 1. 定位 CANN Toolkit
if [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] 未找到 CANN Toolkit，请先 source setenv.bash 或设置 ASCEND_HOME_PATH" >&2
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# 2. 加载 CANN 环境变量（编译器、库路径等）
if [ -f "${ASCEND_HOME_PATH}/setenv.sh" ]; then
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/setenv.sh"
fi

# 3. CMake 配置 + 编译
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
cmake --build "${BUILD_DIR}" -j8

echo "[INFO] 构建完成，产物目录: ${BUILD_DIR}"
