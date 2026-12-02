#!/bin/bash
# add_custom 算子编译脚本
# 用法: bash build.sh [cpu|npu]
set -e

RUN_MODE=${1:-cpu}
CANN_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
BUILD_DIR=build

cd "$(dirname "$0")"
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

if [ "${RUN_MODE}" = "cpu" ]; then
    cmake .. -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH} -DASCEND_CPU_ONLY=ON
    make -j8
    echo "CPU 仿真编译完成: ${BUILD_DIR}/add_custom_kernel"
else
    cmake .. -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH} -DASCEND_CPU_ONLY=OFF
    make -j8
    echo "NPU 编译完成: ${BUILD_DIR}/libadd_custom_host.so"
fi
