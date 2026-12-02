#!/bin/bash
# AddCustom 算子编译脚本
# 用法：./build.sh
# 前置条件：已安装 CANN Toolkit 并执行 source ${ASCEND_HOME}/set_env.sh

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build_out"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

echo "=== 编译 AddCustom 算子工程 ==="
cmake -B "${BUILD_DIR}" -S "${SCRIPT_DIR}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
cmake --build "${BUILD_DIR}" -j8

echo "=== 编译完成，产物见 ${BUILD_DIR} ==="
