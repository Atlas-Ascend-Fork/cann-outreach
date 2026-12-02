#!/bin/bash
# =============================================================================
# build.sh - Relu 算子构建入口
# 用法: bash build.sh [ASCEND_HOME_PATH]
# 依赖: 已安装 CANN Toolkit (默认 /usr/local/Ascend/ascend-toolkit/latest)
# =============================================================================
set -e

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${REPO_DIR}/build"
OUTPUT_DIR="${REPO_DIR}/output"

# CANN Toolkit 路径
if [ -n "$1" ]; then
    ASCEND_HOME_PATH="$1"
elif [ -z "$ASCEND_HOME_PATH" ]; then
    ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "ERROR: CANN Toolkit not found at ${ASCEND_HOME_PATH}"
    echo "Usage: bash build.sh <ASCEND_HOME_PATH>"
    exit 1
fi
echo "Use CANN Toolkit: ${ASCEND_HOME_PATH}"

rm -rf "${BUILD_DIR}" "${OUTPUT_DIR}"
mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

# 编译算子 (自定义算子使用 cmake 驱动的 cmake_build.sh)
cd "${BUILD_DIR}"
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}" \
      "${REPO_DIR}"
make -j8

# 生成算子安装包 (run包)
if [ -f "${BUILD_DIR}/make_gen_ops_meta" ]; then
    bash "${BUILD_DIR}/make_gen_ops_meta" . "${OUTPUT_DIR}" || true
fi

echo "=============================="
echo "Build finished."
echo "Build dir:   ${BUILD_DIR}"
echo "Output dir:  ${OUTPUT_DIR}"
echo "=============================="
