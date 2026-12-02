#!/bin/bash
# add_custom 算子构建脚本
# 依赖 CANN Toolkit 环境变量（在 x86_64/aarch64 Linux 服务器上执行）：
#   source ${ASCEND_HOME}/set_env.sh   # 默认 /usr/local/Ascend/ascend-toolkit
#
# 用法: bash build.sh
set -e

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=${ASCEND_HOME:-/usr/local/Ascend/ascend-toolkit}/latest
fi
echo "ASCEND_HOME_PATH = $ASCEND_HOME_PATH"

BUILD_DIR=build
OUT_DIR=build_out

mkdir -p $BUILD_DIR $OUT_DIR

cmake -B $BUILD_DIR \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_HOME_PATH=$ASCEND_HOME_PATH

cmake --build $BUILD_DIR -j8

cp -r $BUILD_DIR/*.zip $BUILD_DIR/*.run $OUT_DIR/ 2>/dev/null || true
echo "build done, output in ./$OUT_DIR"
