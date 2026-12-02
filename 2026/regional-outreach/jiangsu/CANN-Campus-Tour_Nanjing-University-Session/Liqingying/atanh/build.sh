#!/bin/bash
# atanh 算子构建入口
# 用法: bash build.sh [目标平台，如 Ascend910B1]
set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${CUR_DIR}/build"
TARGET=""

# 解析可选参数：目标平台
if [ $# -ge 1 ]; then
    TARGET="$1"
fi

# 检查 CANN 环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d ~/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=~/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] 未检测到 CANN 工具链，请先 source set_env.sh 或设置 ASCEND_HOME_PATH"
        exit 1
    fi
fi
echo "[INFO] 使用 CANN 路径: ${ASCEND_HOME_PATH}"

source "${ASCEND_HOME_PATH}/bin/setenv.bash" 2>/dev/null || \
    source "${ASCEND_HOME_PATH}/set_env.sh" 2>/dev/null || true

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

if [ -n "${TARGET}" ]; then
    cmake -S "${CUR_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DASCEND_TARGET="${TARGET}"
else
    cmake -S "${CUR_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
fi

cmake --build "${BUILD_DIR}" -j8

echo "[INFO] 构建完成，算子包输出目录: ${BUILD_DIR}"
