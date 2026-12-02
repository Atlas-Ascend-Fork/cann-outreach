#!/bin/bash
# Relu 算子构建入口脚本
# 用法: bash build.sh [CANN工具链路径]，默认使用环境变量 ASCEND_HOME_PATH
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/output"

# CANN 工具链路径
if [ -n "$1" ]; then
    ASCEND_HOME_PATH="$1"
elif [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] CANN toolkit not found at ${ASCEND_HOME_PATH}"
    echo "Usage: bash build.sh <CANN_toolkit_path>"
    exit 1
fi

echo "[INFO] CANN toolkit: ${ASCEND_HOME_PATH}"

# 清理旧构建产物
rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

# 1. Kernel 侧编译（Ascend C -> 二进制算子库）
echo "[INFO] Building kernel side ..."
bash "${ASCEND_HOME_PATH}/bin/ccec" \
    --ccec_only_compile on \
    --aicore_type "AiCore" \
    -I "${ASCEND_HOME_PATH}/include" \
    -I "${SCRIPT_DIR}/op_kernel" \
    -o "${OUTPUT_DIR}/Relu_kernel.o" \
    "${SCRIPT_DIR}"/op_kernel/*.cpp

# 2. Host 侧编译（tiling 与算子注册）
echo "[INFO] Building host side ..."
cmake -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -S "${SCRIPT_DIR}"
cmake --build "${BUILD_DIR}" -j8

cp -f "${BUILD_DIR}"/*.so "${OUTPUT_DIR}/" 2>/dev/null || true

echo "[INFO] Build finished. Output at ${OUTPUT_DIR}"
