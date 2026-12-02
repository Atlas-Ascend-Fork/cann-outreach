#!/bin/bash
# atanh 自定义算子一键编译脚本
# 用法: bash build.sh
# 依赖: 已安装 CANN Toolkit，可通过环境变量 ASCEND_HOME_PATH 指定安装目录

set -e

CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${CURRENT_DIR}/build

# 依赖昇腾 CANN 软件包
if [ -z "${ASCEND_HOME_PATH}" ]; then
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
echo "==> ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"

echo "==> building atanh custom op..."
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}
cmake ..
make -j8

echo "==> build done, output: ${BUILD_DIR}"
