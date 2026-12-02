#!/bin/bash
# InplaceRsqrt 算子构建入口
# 用法: bash build.sh [ASCEND_HOME_PATH]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# CANN 包路径: 优先取环境变量, 其次命令行第 1 参数, 最后默认安装路径
if [ -n "$1" ]; then
    ASCEND_HOME_PATH="$1"
elif [ -z "${ASCEND_HOME_PATH}" ]; then
    ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi
export ASCEND_HOME_PATH

echo "[build.sh] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
make -j$(nproc)

echo "[build.sh] build done, artifacts in ${BUILD_DIR}"
