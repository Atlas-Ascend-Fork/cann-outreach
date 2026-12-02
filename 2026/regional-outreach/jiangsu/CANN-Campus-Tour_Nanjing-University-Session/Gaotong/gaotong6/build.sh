#!/bin/bash
# Ascend C 自定义算子编译脚本
# 用法：bash build.sh [SOC_VERSION] [-v]
# 示例：bash build.sh Ascend910B1 -v

set -e

# 获取工程根目录
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$ROOT_DIR/build_out"
BIN_DIR="$BUILD_DIR/bin"
NAME="add_custom"

# 目标芯片型号，默认 Ascend910B1
SOC_VERSION=${1:-"Ascend910B1"}

echo "INFO: SOC_VERSION = $SOC_VERSION"
echo "INFO: BUILD_DIR   = $BUILD_DIR"

# 清理旧输出
if [ -d "$BUILD_DIR" ]; then
    rm -rf "$BUILD_DIR"
fi
mkdir -p "$BUILD_DIR"

# 检查 CANN 环境变量（CANN 包安装后 source set_env.sh）
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    else
        echo "ERROR: 请先 source CANN 环境变量: source ${ASCEND_HOME}/set_env.sh"
        exit 1
    fi
fi
echo "INFO: ASCEND_HOME_PATH = $ASCEND_HOME_PATH"

cd "$BUILD_DIR"

# 使用 CMake 编译算子（host 侧 + kernel 侧）
cmake -DCMAKE_BUILD_TYPE=Release \
      -DSOC_VERSION="$SOC_VERSION" \
      -DPRODUCT_VERSION="$SOC_VERSION" \
      -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
      "$ROOT_DIR"

make -j8

echo "INFO: 编译完成，产物位于 $BUILD_DIR"
