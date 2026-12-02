#!/bin/bash
# 一键编译 add_custom 算子
# 用法: bash build.sh [CANN工具包路径]
set -e

CANN_PATH=${1:-/usr/local/Ascend/ascend-toolkit/latest}
BUILD_DIR=build

echo "[1/3] CMake configure (CANN: ${CANN_PATH})"
cmake -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH}

echo "[2/3] Build kernels"
cmake --build ${BUILD_DIR} -j8

echo "[3/3] Build host test"
aarch64-linux-gnu-g++ test/main.cpp -o ${BUILD_DIR}/add_custom_npu \
    -I${CANN_PATH}/include \
    -I${CANN_PATH}/runtime/include \
    -L${CANN_PATH}/runtime/lib64/stub \
    -L${BUILD_DIR} -lascendc_kernels_npu -lascendcl

echo "Build done: ${BUILD_DIR}/add_custom_npu"
# 部署到设备运行:
#   adb push ${BUILD_DIR}/add_custom_npu /data/local/tmp/
#   adb shell "cd /data/local/tmp && chmod +x add_custom_npu && ./add_custom_npu"
