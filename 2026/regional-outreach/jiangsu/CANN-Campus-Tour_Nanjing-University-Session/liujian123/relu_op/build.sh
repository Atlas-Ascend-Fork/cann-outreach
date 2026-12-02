#!/bin/bash
# Relu 算子构建入口
# 用法: ./build.sh [SOC_VERSION]
#   SOC_VERSION 为昇腾 SoC 型号，如 Ascend910B1、Ascend310P3 等，默认 Ascend910B1
set -e

SOC_VERSION=${1:-Ascend910B1}
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${ROOT_DIR}/build
OUT_DIR=${ROOT_DIR}/out

rm -rf "${BUILD_DIR}" "${OUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

cd "${BUILD_DIR}"
cmake .. -DSOC_VERSION=${SOC_VERSION} -DCMAKE_BUILD_TYPE=Release
make -j8

# 收集构建产物
find "${BUILD_DIR}" -name "*.so" -exec cp -f {} "${OUT_DIR}/" \;

echo ""
echo "======================================"
echo "构建完成，产物目录: ${OUT_DIR}"
ls -l "${OUT_DIR}"
echo "======================================"
