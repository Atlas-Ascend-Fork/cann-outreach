#!/usr/bin/env bash
# =============================================================================
# build_test.sh —— 编译并运行 add_custom 功能验证程序
#
# 前置条件：
#   1. 已激活 CANN 环境（source .../set_env.sh）；
#   2. 已执行 bash build.sh 编译算子，并已部署算子包
#      （./build/custom_opp_*.run），使 aclnn_add_custom.h 与 libcust_opapi.so 可用。
#
# 用法：
#   bash scripts/build_test.sh [N2] [N1]
#   默认 N2=2, N1=8192（共 16384 元素，满足核函数 Tiling 对齐约束）。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OP_PATH="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${OP_PATH}/build"
TEST_SRC="${SCRIPT_DIR}/test_add_custom.cpp"
TEST_BIN="${BUILD_DIR}/test_add_custom"

# 默认 shape
N2="${1:-2}"
N1="${2:-8192}"

mkdir -p "${BUILD_DIR}"

echo ">>> 编译功能验证程序"
# acl 与算子包库路径通常由 set_env.sh 提供；此处用 -I/-L/-l 显式链接
g++ -std=c++17 -O2 \
    -I"${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/include" \
    -I"${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/opp/vendors/customize}/op_api" \
    -o "${TEST_BIN}" \
    "${TEST_SRC}" \
    -L"${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/lib64" \
    -L"${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/opp/vendors/customize}/op_api" \
    -lacl -lcust_opapi \
    -Wl,-rpath,"${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/lib64" \
    -Wl,-rpath,"${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/opp/vendors/customize}/op_api"

echo ">>> 运行功能验证 (N2=${N2}, N1=${N1})"
"${TEST_BIN}" "${N2}" "${N1}"
