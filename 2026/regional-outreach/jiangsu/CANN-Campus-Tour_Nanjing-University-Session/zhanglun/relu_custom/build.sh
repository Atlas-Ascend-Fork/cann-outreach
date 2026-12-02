#!/bin/bash
# ============================================================================
# Relu 算子构建入口
# 用法: ./build.sh
# 依赖: 已安装 CANN Toolkit 并执行 source ${ASCEND_HOME}/set_env.sh
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ] && [ -z "${ASCEND_HOME}" ]; then
    echo "[WARN] ASCEND_HOME_PATH 未设置，尝试使用默认路径 /usr/local/Ascend"
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

if [ -f "${ASCEND_HOME_PATH}/set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/set_env.sh"
fi

echo "[INFO] project dir : ${SCRIPT_DIR}"
echo "[INFO] build  dir  : ${BUILD_DIR}"

mkdir -p "${BUILD_DIR}"

# 配置
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE=Release

# 编译
cmake --build "${BUILD_DIR}" -j8

echo "[INFO] build finished. Output located in ${BUILD_DIR}"
