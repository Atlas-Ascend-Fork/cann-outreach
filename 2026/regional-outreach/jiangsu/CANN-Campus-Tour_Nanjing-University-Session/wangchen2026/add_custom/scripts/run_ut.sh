#!/bin/bash
# add_custom 算子验证程序（ut）构建并运行脚本
#
# 用法：bash scripts/run_ut.sh
#
# 前提：
#   1. 已加载 CANN 环境变量（source /usr/local/Ascend/cann/set_env.sh）
#   2. 算子包已部署（见 deploy.sh），且已设置 LD_LIBRARY_PATH

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(dirname "${SCRIPT_DIR}")
UT_DIR="${PROJECT_DIR}/ut"
BUILD_DIR="${UT_DIR}/build"

if [ -z "${ASCEND_OPP_PATH:-}" ] && [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "警告: 似乎未加载 CANN 环境变量，请先执行 source /usr/local/Ascend/cann/set_env.sh"
fi

CANN_PREFIX="${CANN_INSTALL_PREFIX:-/usr/local/Ascend/cann}"

cmake -S "${UT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_SKIP_RPATH=TRUE \
    -DCANN_INSTALL_PREFIX="${CANN_PREFIX}"
cmake --build "${BUILD_DIR}" --parallel "$(nproc 2>/dev/null || echo 8)"

cd "${UT_DIR}"
./output/execute_add_op
