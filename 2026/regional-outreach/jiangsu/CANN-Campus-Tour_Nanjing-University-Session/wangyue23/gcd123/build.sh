#!/bin/bash
# gcd123 算子构建入口
# 用法：bash build.sh [SOC_VERSION]   （如 bash build.sh Ascend910B1）
# 前提：已安装 CANN 包并 source set_env.sh（export ASCEND_HOME_PATH=...）
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

# ASCEND_HOME_PATH 兜底推断
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -z "$ASCEND_AICPU_PATH" ]; then
        echo "错误：请先 source CANN 环境变量，如："
        echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
        exit 1
    fi
    export ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
fi
echo "using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

SOC_VERSION="${1:-${SOC_VERSION:-Ascend910B1}}"
RUN_MODE="${RUN_MODE:-npu}"   # npu / cpu（CPU 仿真调试）

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DRUN_MODE="${RUN_MODE}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"

cmake --build . -j"$(nproc)"

echo "=============================================="
echo "构建完成，产物位于 ${BUILD_DIR}"
echo "=============================================="
