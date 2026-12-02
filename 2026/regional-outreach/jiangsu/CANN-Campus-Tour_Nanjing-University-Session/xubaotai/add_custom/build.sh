#!/bin/bash
# build.sh - add_custom 算子构建脚本
#
# 用法：
#   ./build.sh            # 编译 host 测试程序
#   ./build.sh -v         # 编译并运行测试
#
# 前提：已安装 CANN Toolkit，且已设置环境变量：
#   export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   export PATH=$ASCEND_HOME_PATH/bin:$PATH

set -e

# CANN 环境检查
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置，请先 source CANN 环境脚本："
    echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

BUILD_DIR=build
mkdir -p "$BUILD_DIR"

echo "================ 编译 add_custom ================"
cmake -B "$BUILD_DIR" -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build "$BUILD_DIR" -j$(nproc)

echo "================ 编译完成 ================"
echo "可执行文件: $BUILD_DIR/add_custom"

# 运行测试
if [ "$1" = "-v" ]; then
    echo "================ 运行测试 ================"
    "$BUILD_DIR/add_custom"
fi
