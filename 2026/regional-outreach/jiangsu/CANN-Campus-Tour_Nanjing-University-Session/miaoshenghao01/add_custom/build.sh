#!/bin/bash
# add_custom 算子构建入口
# 用法：bash build.sh
# 可选环境变量：ASCEND_CANN_PACKAGE_PATH（默认 /usr/local/Ascend/ascend-toolkit/latest）

set -e

CURRENT_DIR=$(dirname "$(readlink -f "$0")")
BUILD_OUT_DIR=${CURRENT_DIR}/build_out
mkdir -p ${BUILD_OUT_DIR}

if [ -z "${ASCEND_CANN_PACKAGE_PATH}" ]; then
    ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
    export ASCEND_CANN_PACKAGE_PATH
fi
echo "[INFO] ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}"

echo "[INFO] Start building add_custom operator..."
cd ${BUILD_OUT_DIR}
cmake -DASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} ${CURRENT_DIR}
make -j8

echo "[INFO] Build success. Outputs are in ${BUILD_OUT_DIR}"
exit 0
