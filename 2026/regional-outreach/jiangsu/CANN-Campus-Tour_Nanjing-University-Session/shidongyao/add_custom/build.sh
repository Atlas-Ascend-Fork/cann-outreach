#!/bin/bash
# add_custom 算子构建入口
# 用法: ./build.sh [目标芯片型号]，默认 ascend910b
# 前提: 已安装 CANN Toolkit，并已执行 source set_env.sh
set -e

CUR_DIR=$(realpath "$(dirname "$0")")

# CANN Toolkit 路径检测
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d "${HOME}/Ascend/ascend-toolkit/latest" ]; then
        ASCEND_HOME_PATH="${HOME}/Ascend/ascend-toolkit/latest"
    fi
fi
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "ERROR: 未找到 CANN Toolkit，请先 source set_env.sh 或设置 ASCEND_HOME_PATH"
    exit 1
fi
echo "使用 CANN 路径: ${ASCEND_HOME_PATH}"

SOC_VERSION=${1:-"ascend910b"}

BUILD_DIR="${CUR_DIR}/build"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"
cmake .. \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DPRODUCT_TYPE="${SOC_VERSION}"
make -j8

echo "----------------------------------------"
echo "构建完成，产物位于 ${BUILD_DIR}"
