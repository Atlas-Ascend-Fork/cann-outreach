#!/bin/bash
# ReluCustom 算子编译脚本（需先 source CANN 环境变量）
# 用法：bash build.sh [/path/to/CANN-toolkit]
set -e

CANN_PATH=${1:-/usr/local/Ascend/ascend-toolkit/latest}
source ${CANN_PATH}/set_env.sh

mkdir -p build
cd build
cmake .. -DASCEND_CANN_PACKAGE_PATH=${CANN_PATH}
make -j8
