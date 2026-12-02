#!/bin/bash
# add_custom 算子编译脚本
# 用法: bash build.sh            # CPU 调试模式
#       RUN_MODE=npu bash build.sh  # 昇腾上板（生成自定义算子包）

set -e

BUILD_DIR=build
RUN_MODE=${RUN_MODE:-cpu}

rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

if [ "${RUN_MODE}" = "cpu" ]; then
    # CPU 调试模式
    cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}
    make -j8
    echo "=== build done (cpu debug): ${BUILD_DIR}/add_custom ==="
else
    # 昇腾 NPU 模式：使用 CANN 自定义算子编译宏生成算子包
    cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest} \
             -DRUN_MODE=${RUN_MODE}
    make -j8
    echo "=== build done (npu): ${BUILD_DIR} ==="
fi
