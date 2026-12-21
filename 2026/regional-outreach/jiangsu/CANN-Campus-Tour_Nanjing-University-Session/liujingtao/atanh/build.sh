#!/bin/bash
#
# atanh 算子构建脚本
#
# 使用方法:
#   ./build.sh [build_type]
#
# build_type: Release (默认) | Debug
#

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 构建类型
BUILD_TYPE=${1:-Release}

# 检查 CANN 环境
if [ -z "$ASCEND_TOOLKIT_HOME" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "Warning: ASCEND_TOOLKIT_HOME not set, using default path"
        export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
    else
        export ASCEND_TOOLKIT_HOME=$ASCEND_HOME_PATH
    fi
fi

echo "Using ASCEND toolkit: $ASCEND_TOOLKIT_HOME"

# 创建构建目录
BUILD_DIR="build_${BUILD_TYPE}"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# 运行 CMake
echo "Configuring with CMake..."
cmake -DCMAKE_BUILD_TYPE=$BUILD_TYPE ..

# 编译
echo "Building..."
make -j$(nproc)

echo ""
echo "Build completed successfully!"
echo "Output directory: $SCRIPT_DIR/$BUILD_DIR"
echo ""
echo "Libraries:"
ls -lh *.so 2>/dev/null || echo "No .so files found"