#!/usr/bin/env bash
# =============================================================================
# add_custom 算子测试入口脚本
#
# 前置条件:
#   1. 算子包已构建并安装（顶层 ./build.sh 之后执行 ./build/custom_opp_*.run），
#      即 $ASCEND_OPP_PATH/vendors/customize/op_api 目录存在
#   2. 已 source CANN 环境（ASCEND_HOME_PATH 已设置）
#
# 用法:
#   bash scripts/run_test.sh
#
# 流程:
#   1. 设置单算子 API 库搜索路径（LD_LIBRARY_PATH）
#   2. 编译 scripts/test_add_custom/ 下的测试程序 execute_add_op
#   3. 运行测试程序，按元素比对 z 与 golden(x + y)，输出 PASS / FAIL
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TEST_DIR="${SCRIPT_DIR}/test_add_custom"
BUILD_DIR="${TEST_DIR}/build"

CANN_INSTALL_PREFIX="${ASCEND_HOME_PATH}"
OPP_VENDOR_PATH="${ASCEND_OPP_PATH:-${CANN_INSTALL_PREFIX}/opp}/vendors/customize"

# ---- 1. 环境检查 ---------------------------------------------------------------
if [ -z "${CANN_INSTALL_PREFIX}" ]; then
    echo "[ERROR] 环境变量 ASCEND_HOME_PATH 未设置，请先 source CANN 环境。"
    exit 1
fi

if [ ! -d "${OPP_VENDOR_PATH}/op_api" ]; then
    echo "[ERROR] 未找到算子包: ${OPP_VENDOR_PATH}/op_api"
    echo "        请先构建并安装算子包:"
    echo "            cd ${PROJECT_DIR} && ./build.sh && ./build/custom_opp_*.run"
    exit 1
fi

# ---- 2. 设置单算子 API 库搜索路径 ----------------------------------------------
export LD_LIBRARY_PATH="${OPP_VENDOR_PATH}/op_api/lib:${LD_LIBRARY_PATH}"

# ---- 3. 编译测试程序 ------------------------------------------------------------
echo "[INFO] 编译测试程序..."
cmake -S "${TEST_DIR}" -B "${BUILD_DIR}" -DCANN_INSTALL_PREFIX="${CANN_INSTALL_PREFIX}"
cmake --build "${BUILD_DIR}" --parallel 8

# ---- 4. 运行测试 ----------------------------------------------------------------
echo "[INFO] 运行测试程序..."
"${BUILD_DIR}/output/execute_add_op"
