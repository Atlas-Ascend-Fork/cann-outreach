#!/bin/bash
# gcd123 算子工程构建入口
# 用法：
#   bash build.sh [输出目录]            # 默认使用 ./build_out
# 环境要求：
#   已安装 CANN Toolkit 并执行 source set_env.sh
set -e

CUR_DIR=$(dirname "$(readlink -f "$0")")
BUILD_OUT_DIR="$1"
if [ -z "$BUILD_OUT_DIR" ]; then
    BUILD_OUT_DIR="$CUR_DIR/build_out"
fi

# CANN 环境检查
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -e /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
    elif [ -e ~/Ascend/ascend-toolkit/set_env.sh ]; then
        source ~/Ascend/ascend-toolkit/set_env.sh
    else
        echo "[ERROR] 未检测到 CANN Toolkit，请先 source set_env.sh" >&2
        exit 1
    fi
fi

echo "==================== gcd123 build ===================="
echo "源码目录 : $CUR_DIR"
echo "输出目录 : $BUILD_OUT_DIR"

cmake -B "$BUILD_OUT_DIR" -S "$CUR_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build "$BUILD_OUT_DIR" -j8

echo "[INFO] 构建完成，产物位于: $BUILD_OUT_DIR"
