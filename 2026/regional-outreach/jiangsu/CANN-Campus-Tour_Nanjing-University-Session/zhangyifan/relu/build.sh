#!/bin/bash
# Relu 算子一键构建脚本
# 用法: ./build.sh [ASCEND_HOME_PATH]，默认取环境变量 ASCEND_HOME_PATH
set -e

ASCEND_HOME="${1:-$ASCEND_HOME_PATH}"
if [ -z "$ASCEND_HOME" ]; then
    ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
    echo "未指定 ASCEND_HOME_PATH，使用默认: $ASCEND_HOME"
fi

BUILD_DIR="$(dirname "$0")/build"
mkdir -p "$BUILD_DIR"

cmake -S "$(dirname "$0")" -B "$BUILD_DIR" \
    -DCMAKE_ASCEND_HOME="$ASCEND_HOME" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j$(nproc)

echo "构建完成，产物位于 $BUILD_DIR"
