#!/bin/bash
# add_custom 算子构建入口
# 用法: ./build.sh <SoC型号，可选，默认 Ascend910B>
set -e

SOC_VERSION=${1:-Ascend910B}
TARGET=${2:-avx}
BUILD_DIR=$(pwd)/build_out

echo "[add_custom] SoC version : ${SOC_VERSION}"
echo "[add_custom] build dir   : ${BUILD_DIR}"

# 使用 CANN 提供的 CMake 构建流程
if [ -f "$(dirname $0)/CMakeLists.txt" ]; then
    cmake -B "${BUILD_DIR}" \
          -DCMAKE_BUILD_TYPE=Release \
          -DSOC_VERSION="${SOC_VERSION}" \
          -DTARGET="${TARGET}"
    cmake --build "${BUILD_DIR}" -j
    echo "[add_custom] build success, output in ${BUILD_DIR}"
else
    echo "[add_custom] CMakeLists.txt not found" >&2
    exit 1
fi
