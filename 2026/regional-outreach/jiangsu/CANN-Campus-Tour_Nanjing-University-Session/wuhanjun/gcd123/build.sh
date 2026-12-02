#!/bin/bash
# build.sh — gcd123 自定义算子构建入口
# 用法: bash build.sh [CPU|ASCEND]  (默认 ASCEND)

set -e

CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_TYPE=${1:-ASCEND}

BUILD_DIR=${CUR_DIR}/build_out
mkdir -p ${BUILD_DIR}

echo "[INFO] Start building operator gcd123, BUILD_TYPE=${BUILD_TYPE}"

cd ${BUILD_DIR}
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

echo "[INFO] Build finished. Outputs are in ${BUILD_DIR}"
