#!/bin/bash
# add_custom 算子编译脚本
# 用法: bash build.sh <SOC_VERSION>   如 bash build.sh Ascend910B1
set -e

# Ascend CANN 工具包路径（按实际安装路径修改）
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
export PATH=${ASCEND_HOME_PATH}/bin:${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin:$PATH
export PYTHONPATH=${ASCEND_HOME_PATH}/python:$PYTHONPATH
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:$LD_LIBRARY_PATH

SOC_VERSION=${1:-Ascend910B1}
BUILD_DIR=$(dirname $(realpath $0))/build_out
mkdir -p ${BUILD_DIR}

echo "==> 编译 add_custom, SOC_VERSION=${SOC_VERSION}"

# 1. 生成 kernel 二进制
mkdir -p ${BUILD_DIR}/kernel
${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin/cce_rt.bin \
    --case_file_path=$(dirname $0)/op_kernel/add_custom.cpp \
    --out_path=${BUILD_DIR}/kernel \
    --target=${SOC_VERSION} 2>/dev/null \
    || ${ASCEND_HOME_PATH}/bin/knight --mode aicore \
        --src=$(dirname $0)/op_kernel/add_custom.cpp \
        --output=${BUILD_DIR}/kernel \
        --target=${SOC_VERSION}

# 2. 编译 host 侧 so（cmake）
cmake -B $(dirname $0)/build -S $(dirname $0) \
      -DASCEND_HOME_PATH=${ASCEND_HOME_PATH}
cmake --build $(dirname $0)/build -j

echo "==> 编译完成, 产物位于 ${BUILD_DIR}"
