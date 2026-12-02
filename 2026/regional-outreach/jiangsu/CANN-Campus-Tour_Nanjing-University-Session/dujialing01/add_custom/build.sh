#!/bin/bash
# add_custom 算子构建入口
# 用法: ./build.sh [CANN 安装路径]
# 默认使用 /usr/local/Ascend/ascend-toolkit/latest 或环境变量 ASCEND_CANN_PACKAGE_PATH

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build

# 1. 确定 CANN 包路径
if [ -n "$1" ]; then
    CANN_PATH="$1"
elif [ -n "$ASCEND_CANN_PACKAGE_PATH" ]; then
    CANN_PATH="$ASCEND_CANN_PACKAGE_PATH"
else
    CANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

if [ ! -d "$CANN_PATH" ]; then
    echo "ERROR: CANN package not found at $CANN_PATH"
    echo "Usage: ./build.sh <cann_install_path>"
    exit 1
fi
echo "Using CANN package: $CANN_PATH"

# 2. 编译
mkdir -p "$BUILD_DIR"
cmake -B "$BUILD_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="$CANN_PATH" \
      -S "$SCRIPT_DIR"
cmake --build "$BUILD_DIR" -j8

echo "Build done. Output: $BUILD_DIR/add_custom"
