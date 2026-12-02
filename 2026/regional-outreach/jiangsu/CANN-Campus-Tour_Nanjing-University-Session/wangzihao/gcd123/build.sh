#!/bin/bash
# gcd123 算子构建入口脚本
# 用法: ./build.sh [CANN 安装路径]
# 默认 CANN 安装路径: /usr/local/Ascend/ascend-toolkit/latest
# 也可通过环境变量 ASCEND_CANN_PACKAGE_PATH 指定，或先 source CANN 环境:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
if [ -n "$1" ]; then
    export ASCEND_CANN_PACKAGE_PATH="$1"
fi
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    export ASCEND_CANN_PACKAGE_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "错误: 未找到 CANN 安装路径 $ASCEND_CANN_PACKAGE_PATH" >&2
    echo "请通过 ./build.sh <CANN 安装路径> 或环境变量 ASCEND_CANN_PACKAGE_PATH 指定" >&2
    exit 1
fi

BUILD_DIR="${PROJECT_ROOT}/build"
OUT_DIR="${PROJECT_ROOT}/out"

echo "==> 配置构建 (CANN: ${ASCEND_CANN_PACKAGE_PATH})"
cmake -S "$PROJECT_ROOT" -B "$BUILD_DIR" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" \
    -DCMAKE_BUILD_TYPE=Release

echo "==> 编译"
cmake --build "$BUILD_DIR" -j$(nproc)

echo "==> 安装产物到 ${OUT_DIR}"
cmake --install "$BUILD_DIR" --prefix "$OUT_DIR"

echo "==> 构建完成"
echo "算子固件/Host 产物位于: ${OUT_DIR}"
echo "可运行 scripts/pack_project.sh 打包交付目录"
