#!/bin/bash
# atanh 算子构建入口
# 用法: ./build.sh [MODE]
#   MODE=build   编译 Host + Kernel 并安装到 build_out（默认）
#   MODE=clean   清理构建产物
set -e

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_OUT=${CUR_DIR}/build_out
MODE=${1:-build}

if [ "$MODE" = "clean" ]; then
    rm -rf "${BUILD_OUT}"
    echo "cleaned ${BUILD_OUT}"
    exit 0
fi

if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
    echo "ASCEND_CANN_PACKAGE_PATH not set, using default: ${ASCEND_CANN_PACKAGE_PATH}"
fi

mkdir -p "${BUILD_OUT}"
cd "${BUILD_OUT}"

cmake -DCMAKE_BUILD_TYPE=Release "${CUR_DIR}"
make -j$(nproc)
make install

echo "===================="
echo "build success, output dir: ${BUILD_OUT}"
