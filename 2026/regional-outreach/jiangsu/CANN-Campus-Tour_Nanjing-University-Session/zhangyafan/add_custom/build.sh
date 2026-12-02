#!/bin/bash
# =====================================================================
# add_custom 算子构建入口
# 用法：
#   ./build.sh                                # 使用默认 CANN 路径
#   ./build.sh /usr/local/Ascend/ascend-toolkit/latest
# =====================================================================
set -e

# CANN 软件包路径：优先取第一个入参，其次取环境变量 ASCEND_TOOLKIT_HOME
DEFAULT_CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
if [ -n "$1" ]; then
    ASCEND_CANN_PACKAGE_PATH="$1"
elif [ -n "$ASCEND_TOOLKIT_HOME" ]; then
    ASCEND_CANN_PACKAGE_PATH="$ASCEND_TOOLKIT_HOME"
else
    ASCEND_CANN_PACKAGE_PATH="$DEFAULT_CANN_PATH"
fi

if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "ERROR: CANN package not found at $ASCEND_CANN_PACKAGE_PATH"
    echo "usage: ./build.sh <CANN_PACKAGE_PATH>"
    exit 1
fi
echo "Use CANN package: $ASCEND_CANN_PACKAGE_PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
OUT_DIR="$SCRIPT_DIR/build_out"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cmake -B "$BUILD_DIR" \
    -S "$SCRIPT_DIR" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH"

cmake --build "$BUILD_DIR" -j8

echo "Build done. Package output in: $BUILD_DIR"
