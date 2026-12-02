#!/bin/bash
# atanh 算子构建入口
# 用法：bash build.sh [CANN包路径] [算子类型]
# 例如：bash build.sh /usr/local/Ascend/ascend-toolkit/latest OPrime
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
CANN_PATH=${1:-/usr/local/Ascend/ascend-toolkit/latest}
OP_TYPE=${2:-OPrime}
BUILD_DIR=${CUR_DIR}/dist

mkdir -p ${BUILD_DIR}

echo "=== atanh: cmake configure ==="
cd ${BUILD_DIR}
cmake ${CUR_DIR} \
    -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH} \
    -DCMAKE_BUILD_TYPE=Release

echo "=== atanh: build ==="
make -j8

echo "=== atanh: install ==="
make install

echo "=== atanh: build done, output in ${BUILD_DIR} ==="
