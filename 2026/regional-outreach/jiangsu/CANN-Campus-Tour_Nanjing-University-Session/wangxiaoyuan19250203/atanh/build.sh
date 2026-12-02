#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh [CPU|Simulator|AscendXX] [Debug|Release]
# 默认目标平台为 CPU（昇腾 CPU 模拟环境），与官方样例保持一致。

set -e

export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-${ASCEND_CANN_PACKAGE_PATH}}
export CANN_COMPILER_PATH=${CANN_COMPILER_PATH:-${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec}

BUILD_TYPE=Release
if [ "$2" = "Debug" ]; then
    BUILD_TYPE=Debug
fi

TARGET_PLATFORM=${1:-CPU}
BUILD_DIR=build_out/${TARGET_PLATFORM}/${BUILD_TYPE}

echo "INFO: 构建平台 = ${TARGET_PLATFORM}, 构建类型 = ${BUILD_TYPE}"
echo "INFO: CANN 路径 = ${ASCEND_CANN_PACKAGE_PATH}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DTARGET_PLATFORM="${TARGET_PLATFORM}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}"

cmake --build "${BUILD_DIR}" -j8

echo "INFO: 构建完成，产物位于 ${BUILD_DIR}"
