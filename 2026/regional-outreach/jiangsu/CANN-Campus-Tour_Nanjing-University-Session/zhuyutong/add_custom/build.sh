#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="add_custom"
BUILD_DIR="build"
OUTPUT_DIR="${BUILD_DIR}/out"

# CANN 环境变量
if [ -z "${ASCEND_HOME:-}" ]; then
    ASCEND_HOME="/usr/local/Ascend/ascend-toolkit/latest"
fi
export ASCEND_HOME

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    ASCEND_TOOLKIT_HOME="${ASCEND_HOME}"
fi
export ASCEND_TOOLKIT_HOME

if [ -z "${ASCEND_CPP_HOME:-}" ]; then
    ASCEND_CPP_HOME="${ASCEND_HOME}/aarch64-linux/ascendc"
fi
export ASCEND_CPP_HOME

echo "[INFO] Building operator: ${OP_NAME}"
echo "[INFO] ASCEND_HOME: ${ASCEND_HOME}"

mkdir -p "${OUTPUT_DIR}"

# 编译 Kernel 侧算子（ascendc 编译器）
echo "[INFO] Compiling kernel..."
"${ASCEND_CPP_HOME}/bin/ascendc" \
    -c op_kernel/${OP_NAME}.cpp \
    -o "${OUTPUT_DIR}/${OP_NAME}.o" \
    -I op_kernel \
    -I "${ASCEND_CPP_HOME}/include" \
    --npu-arch=ascend910b

# 编译 Host 侧算子（C++ 编译器）
echo "[INFO] Compiling host..."
g++ -std=c++17 -c op_host/${OP_NAME}.cpp \
    -o "${OUTPUT_DIR}/${OP_NAME}_host.o" \
    -I op_host \
    -I "${ASCEND_HOME}/aarch64-linux/include" \
    -I "${ASCEND_HOME}/aarch64-linux/ascendc/include"

# 链接生成算子动态库
echo "[INFO] Linking..."
g++ -shared -o "${OUTPUT_DIR}/lib${OP_NAME}.so" \
    "${OUTPUT_DIR}/${OP_NAME}_host.o" \
    -L"${ASCEND_HOME}/aarch64-linux/lib64" \
    -lascendcl

echo "[INFO] Build completed: ${OUTPUT_DIR}/lib${OP_NAME}.so"