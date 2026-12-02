#!/bin/bash
# 编译 aclnn 验证测试程序（依赖已安装的算子包，参考 examples 的链接方式）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/cann
fi

VENDOR_DIR="${ASCEND_HOME_PATH}/opp/vendors/add_custom"
CUSTOM_OP_INCLUDE_DIR="${VENDOR_DIR}/op_api/include"
CUSTOM_OP_LIB_DIR="${VENDOR_DIR}/op_api/lib"

if [ ! -f "${CUSTOM_OP_INCLUDE_DIR}/aclnn_add_custom.h" ]; then
    echo "[ERROR] 未找到自定义算子头文件 aclnn_add_custom.h:"
    echo "  ${CUSTOM_OP_INCLUDE_DIR}"
    echo "请先执行 bash build.sh，再执行 bash scripts/run_test.sh（会自动安装算子包）。"
    exit 1
fi
if [ ! -f "${CUSTOM_OP_LIB_DIR}/libcust_opapi.so" ]; then
    echo "[ERROR] 未找到自定义算子库 libcust_opapi.so:"
    echo "  ${CUSTOM_OP_LIB_DIR}"
    exit 1
fi

echo "[INFO] 自定义算子头文件目录: ${CUSTOM_OP_INCLUDE_DIR}"

BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

echo "[INFO] 编译测试程序..."
g++ -std=c++17 "${SCRIPT_DIR}/test_aclnn_add_custom.cpp" -o "${BUILD_DIR}/test_aclnn_add_custom" \
    -I "${CUSTOM_OP_INCLUDE_DIR}" \
    -I "${ASCEND_HOME_PATH}/include" \
    -L "${CUSTOM_OP_LIB_DIR}" \
    -L "${ASCEND_HOME_PATH}/lib64" \
    -lcust_opapi -lascendcl -lnnopbase -lopapi \
    -Wl,-rpath,"${CUSTOM_OP_LIB_DIR}" \
    -Wl,-rpath,"${ASCEND_HOME_PATH}/lib64"

echo "[INFO] 测试程序已编译: ${BUILD_DIR}/test_aclnn_add_custom"
