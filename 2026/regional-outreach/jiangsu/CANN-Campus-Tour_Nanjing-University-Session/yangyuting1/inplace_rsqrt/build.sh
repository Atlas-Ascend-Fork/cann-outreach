#!/bin/bash
# InplaceRsqrt 自定义算子编译脚本（升级版）
# 用法: bash build.sh [-v SoCVersion] [-t]
#   -v  目标 SoC 版本（默认 Ascend910B）
#   -t  同时编译 ACL 测试程序
set -e

SOC_VERSION=Ascend910B
BUILD_TEST=0
while getopts "v:t" opt; do
  case $opt in
    v) SOC_VERSION=$OPTARG ;;
    t) BUILD_TEST=1 ;;
    *) echo "usage: bash build.sh [-v SoCVersion] [-t]" && exit 1 ;;
  esac
done

CANN_PATH=${CANN_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
ROOT=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${ROOT}/build
rm -rf ${BUILD_DIR} && mkdir -p ${BUILD_DIR}

# 1) Kernel 侧：AscendC 编译器编译 aicore 代码
ascendc \
  --code-type=kernel \
  --internal-math=false \
  --instruction-type=VEC \
  -DSOC_VERSION=${SOC_VERSION} \
  -I${ROOT}/op_kernel -I${CANN_PATH}/include \
  -o ${BUILD_DIR}/inplace_rsqrt_kernel.o \
  ${ROOT}/op_kernel/inplace_rsqrt_kernel.cpp

# 2) Host 侧：cmake 编译算子库 libinplace_rsqrt.so
cd ${BUILD_DIR}
cmake ${ROOT} -DCANN_PATH=${CANN_PATH} -DASCEND_PRODUCT=${SOC_VERSION}
make -j8

# 3) 可选：编译 ACL 测试程序（在昇腾机器上运行）
if [ ${BUILD_TEST} -eq 1 ]; then
  g++ -std=c++14 -O2 \
    -I${CANN_PATH}/include \
    -I${ROOT}/op_host \
    -o ${BUILD_DIR}/inplace_rsqrt_test \
    ${ROOT}/test/inplace_rsqrt_test.cpp \
    -L${CANN_PATH}/lib64 -lascendcl -lpthread
  echo "test binary: ${BUILD_DIR}/inplace_rsqrt_test"
fi

echo "==== BUILD SUCCESS ===="
echo "kernel : ${BUILD_DIR}/inplace_rsqrt.o"
echo "hostlib: ${BUILD_DIR}/libinplace_rsqrt.so"
