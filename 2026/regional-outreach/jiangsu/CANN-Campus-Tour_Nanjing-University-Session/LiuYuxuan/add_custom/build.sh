#!/bin/bash
# build.sh — add_custom 算子构建入口
# 用法: bash build.sh [ASCEND_CANN_PACKAGE_PATH]
# 例如: bash build.sh /usr/local/Ascend

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/build_out"

# CANN 软件包路径（默认为常用安装路径，可通过第一个参数覆盖）
ASCEND_HOME_PATH="${1:-/usr/local/Ascend}"
export ASCEND_HOME_PATH

echo "========== 构建 add_custom 算子 =========="
echo "CANN 路径: ${ASCEND_HOME_PATH}"

rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

cd "${BUILD_DIR}"
cmake -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
      -DCMAKE_BUILD_TYPE=Release \
      ..
make -j8

# 收集构建产物
if [ -f "${BUILD_DIR}/*.om" ]; then
    cp "${BUILD_DIR}"/*.om "${OUTPUT_DIR}"/ 2>/dev/null || true
fi
cp -f "${BUILD_DIR}"/add_custom* "${OUTPUT_DIR}"/ 2>/dev/null || true

echo "========== 构建完成，产物位于 ${OUTPUT_DIR} =========="
