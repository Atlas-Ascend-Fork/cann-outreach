#!/bin/bash
# add_custom 算子构建脚本
set -e

# CANN 包路径，可通过环境变量覆盖
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

echo "Using CANN: ${ASCEND_CANN_PACKAGE_PATH}"

BUILD_DIR=build_out
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" .

cmake --build "${BUILD_DIR}" -j8

echo "Build finished. Outputs are in ${BUILD_DIR}"
