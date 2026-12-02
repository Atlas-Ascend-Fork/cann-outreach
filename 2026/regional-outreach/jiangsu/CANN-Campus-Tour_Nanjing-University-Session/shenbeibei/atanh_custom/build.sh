#!/bin/bash
# atanh 算子构建入口
# 用法: ./build.sh [CANN 安装路径]，默认 /usr/local/Ascend/ascend-toolkit/latest
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"
CANN_PACKAGE_PATH="${1:-/usr/local/Ascend/ascend-toolkit/latest}"

if [ ! -d "${CANN_PACKAGE_PATH}" ]; then
    echo "[ERROR] 未找到 CANN 包路径: ${CANN_PACKAGE_PATH}"
    echo "        请通过 ./build.sh <CANN安装路径> 指定"
    exit 1
fi

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"
cmake .. -DCANN_PACKAGE_PATH="${CANN_PACKAGE_PATH}"
make -j8
make install

echo "构建完成，产物位于 ${BUILD_DIR}"
