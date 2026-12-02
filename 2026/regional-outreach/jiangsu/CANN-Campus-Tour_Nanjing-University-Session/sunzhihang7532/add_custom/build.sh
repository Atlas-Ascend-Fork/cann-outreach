#!/bin/bash
# build.sh — add_custom 算子编译脚本
# 用法：bash build.sh [SOC_VERSION] [CANN_PATH]
#   SOC_VERSION: ascend910b / ascend310b 等，默认 ascend910b
#   CANN_PATH:   CANN 安装目录，默认 /usr/local/Ascend/ascend-toolkit/latest

set -e

SOC_VERSION=${1:-ascend910b}
CANN_PATH=${2:-/usr/local/Ascend/ascend-toolkit/latest}
BUILD_DIR=./build
OUTPUT_DIR=./output

echo "==> SOC_VERSION = ${SOC_VERSION}"
echo "==> CANN_PATH   = ${CANN_PATH}"

rm -rf ${BUILD_DIR} ${OUTPUT_DIR}
mkdir -p ${BUILD_DIR} ${OUTPUT_DIR}

# ---------- 1. kernel 侧编译 ----------
echo "==> [1/2] 编译 kernel (bisheng_compiler)..."
for src in ./op_kernel/*.cpp; do
    obj=$(basename "${src%.cpp}.o")
    ${CANN_PATH}/compiler/ccec_compiler/bin/bisheng_compiler \
        --kernel-name=add_custom \
        --target=${SOC_VERSION} \
        -m0 \
        --diag_warning=eidle \
        --diag_error=secsied \
        -I${CANN_PATH}/include \
        -I./op_kernel \
        -c ${src} \
        -o ${BUILD_DIR}/${obj}
    echo "    ${src} -> ${BUILD_DIR}/${obj}"
done

# ---------- 2. host 侧编译 ----------
echo "==> [2/2] 编译 host 侧算子信息库..."
cmake -B ${BUILD_DIR} \
    -DCANN_PATH=${CANN_PATH} \
    -DSOC_VERSION=${SOC_VERSION} \
    -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD_DIR} -j

# ---------- 3. 打包输出 ----------
cp ${BUILD_DIR}/*.so ${OUTPUT_DIR}/ 2>/dev/null || true
cp ${BUILD_DIR}/*.o  ${OUTPUT_DIR}/ 2>/dev/null || true

echo "==> 编译完成，产物位于 ${OUTPUT_DIR}/"
echo "    - libadd_custom.so   (host 算子信息库)"
echo "    - add_custom.o       (kernel 二进制)"
