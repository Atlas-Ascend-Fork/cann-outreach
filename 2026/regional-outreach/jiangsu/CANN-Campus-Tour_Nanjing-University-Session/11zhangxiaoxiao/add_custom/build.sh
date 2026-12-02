#!/bin/bash
# 一键编译脚本: 生成自定义算子包 custom_opp_*_run/linux-*.run
# 用法: bash build.sh [CANN安装路径, 默认 /usr/local/Ascend/ascend-toolkit/latest]
set -e

ARCH_OS=$(uname -m)
CANN_PATH=${1:-/usr/local/Ascend/ascend-toolkit/latest}
BUILD_DIR=build

mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH} \
      ..
make -j8
cd ..

echo "=============================================================="
echo "Build success. Operator package:"
ls -l ${BUILD_DIR}/*.run 2>/dev/null || true
