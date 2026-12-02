#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh [输出目录，默认 ./build]
set -e

# 若未设置 CANN 路径，尝试默认安装位置
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d /usr/local/Ascend/CANN ]; then
        export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/CANN
    fi
fi

if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "[ERROR] 请先通过 source <CANN 安装路径>/bin/setenv.bash 配置环境变量"
    exit 1
fi

BUILD_DIR=${1:-./build}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "[INFO] CANN package: $ASCEND_CANN_PACKAGE_PATH"
echo "[INFO] build dir   : $BUILD_DIR"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake .. \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" \
    -DCMAKE_BUILD_TYPE=Release

make -j$(nproc)

echo "[INFO] 构建完成，产物位于 $BUILD_DIR"
