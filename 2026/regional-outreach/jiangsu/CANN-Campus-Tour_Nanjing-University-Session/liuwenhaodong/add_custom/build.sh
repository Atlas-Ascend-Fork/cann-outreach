#!/bin/bash
#
# add_custom 算子工程构建入口脚本
#
# 用法：
#   bash build.sh
#
# 可选环境变量：
#   ASCEND_HOME_PATH   CANN 软件包安装路径，默认 /usr/local/Ascend/cann
#   SOC_VERSION        目标 AI 处理器（如 ascend910b / ascend310b），默认 ascend910b
#
# 构建成功后在 build/ 目录下生成算子安装包 custom_opp_*.run，
# 部署方法见 README.md 第四节。
#

set -e

CUR_PATH=$(cd "$(dirname "$0")" && pwd)

export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
SOC_VERSION=${SOC_VERSION:-ascend910b}

echo "[build] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"
echo "[build] SOC_VERSION      = ${SOC_VERSION}"

if [ ! -d "${ASCEND_HOME_PATH}" ]; then
    echo "[build][ERROR] CANN 安装路径不存在: ${ASCEND_HOME_PATH}"
    echo "[build] 请先加载 CANN 环境变量（如 source /usr/local/Ascend/cann/set_env.sh），或通过 ASCEND_HOME_PATH 环境变量指定。"
    exit 1
fi

BUILD_DIR=${CUR_PATH}/build
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cmake -S "${CUR_PATH}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}" \
    -DASCEND_COMPUTE_UNIT="${SOC_VERSION}"

cmake --build "${BUILD_DIR}" --target binary package --parallel 8

echo "[build] 构建完成，算子安装包: ${BUILD_DIR}/custom_opp_*.run"
echo "[build] 部署方式: ./build/custom_opp_*.run（详见 README.md）"
