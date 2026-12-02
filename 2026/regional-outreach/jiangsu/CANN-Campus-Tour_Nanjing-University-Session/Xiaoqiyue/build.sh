#!/bin/bash
# Atanh自定义算子编译脚本
# 依赖: 安装了CANN toolkit的Linux(昇腾)机器
set -e

ROOTDIR=$(cd $(dirname "$0"); pwd)
CANN_PATH=${CANN_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
BUILD_DIR=${ROOTDIR}/build
mkdir -p "${BUILD_DIR}"

echo "== 编译 op_host (tiling, 主机侧, g++) =="
mkdir -p "${ROOTDIR}/op_host/build"
cd "${ROOTDIR}/op_host/build"
cmake .. -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="${CANN_PATH}"
make -j
cd "${ROOTDIR}"

echo "== 编译 op_kernel (kernel, 设备侧, bisheng) =="
BISHENG=${CANN_PATH}/x86_64-linux/bin/bisheng-c++
[ -x "${BISHENG}" ] || BISHENG=${CANN_PATH}/x86_64-linux/bin/bisheng
mkdir -p "${ROOTDIR}/op_kernel/build"
cd "${ROOTDIR}/op_kernel/build"
cmake .. -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH="${CANN_PATH}" \
    -DCMAKE_CXX_COMPILER="${BISHENG}"
make -j
cd "${ROOTDIR}"

echo "== 编译完成, 产物在 ${BUILD_DIR} =="
ls -l "${BUILD_DIR}"
