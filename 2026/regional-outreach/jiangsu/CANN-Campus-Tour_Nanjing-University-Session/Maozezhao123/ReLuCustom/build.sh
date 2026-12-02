#!/bin/bash
# ReLuCustom 算子编译脚本（基于 CANN 自定义算子编译方式）
# 用法: bash build.sh
set -e

# 1. 配置 CANN 环境变量（按实际安装路径修改）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd "$(dirname "$0")"
BUILD_DIR=build
rm -rf ${BUILD_DIR}
mkdir -p ${BUILD_DIR}

# 2. 编译算子（生成 *.o / kernel 库 / 算子 json）
cd ${BUILD_DIR}
cmake .. \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH} \
    -DRUN_MODE=npu

make -j8
echo "====== 编译完成，产物在 build/ 目录 ======"
