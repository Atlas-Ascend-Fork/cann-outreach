#!/bin/bash
# add_custom 算子编译脚本
# 用法: ./build.sh [-v]   （SOC_VERSION / ASCEND_CANN_PACKAGE_PATH 可通过环境变量指定）

set -e

# 1. 环境配置（按实际安装路径调整）
export ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
export SOC_VERSION=${SOC_VERSION:-Ascend910B1}          # 芯片型号：Ascend910B1 / Ascend310B1 等
export COMPILE_CPP_64=${COMPILE_CPP_64:-1}

BUILD_DIR=$(dirname "$(readlink -f "$0")")/build
OP_HOST_DIR=$(dirname "$(readlink -f "$0")")/op_host
OP_KERNEL_DIR=$(dirname "$(readlink -f "$0")")/op_kernel

if [ -d "${ASCEND_CANN_PACKAGE_PATH}/bin" ]; then
    source "${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

VERBOSE_FLAG=""
[ "$1" == "-v" ] && VERBOSE_FLAG="VERBOSE=1"

# 2. 编译算子kernel（add_custom_xxx.o）与Host侧实现（libadd_custom_host.so）
cmake .. \
    -DCMAKE_CXX_COMPILER=g++ \
    -DCMAKE_SKIP_RPATH=TRUE \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DOP_KERNEL_DIR="${OP_KERNEL_DIR}" \
    -DOP_HOST_DIR="${OP_HOST_DIR}"

make ${VERBOSE_FLAG} -j8

echo "-------------------- build success --------------------"
echo "outputs: ${BUILD_DIR}"
