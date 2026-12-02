#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh [-v]
# 可通过环境变量指定 CANN 包路径，例如:
#   export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# CANN 包路径（默认取环境变量，否则使用默认安装路径）
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi

if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "ERROR: CANN package not found at $ASCEND_CANN_PACKAGE_PATH"
    echo "Please set ASCEND_CANN_PACKAGE_PATH to your CANN installation."
    exit 1
fi
echo "Using CANN package: $ASCEND_CANN_PACKAGE_PATH"

# 加载 CANN 环境变量
if [ -f "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash" ]; then
    source "$ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash"
fi

BUILD_DIR="$SCRIPT_DIR/build"
mkdir -p "$BUILD_DIR"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH"

cmake --build "$BUILD_DIR" -j8

echo "Build finished. Outputs are in $BUILD_DIR"
