#!/usr/bin/env bash
#===============================================================================
# add_custom 算子验证脚本
#
# 功能：编译 aclnn 单算子 API 验证程序（test_add_custom.cpp）并运行，
#       将算子输出与 Host 侧参考实现逐元素比对。
#
# 前置条件：
#   1. 已加载 CANN 环境（或设置 CANN_HOME 环境变量，默认 /usr/local/Ascend/cann）；
#   2. 已安装算子包：./build/custom_opp_*.run
#
# 用法：
#   bash scripts/test.sh
#
# 成功标志：程序输出 test pass
#===============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- 1. 加载 CANN 环境 ----------
CANN_HOME="${CANN_HOME:-/usr/local/Ascend/cann}"
if [ ! -f "${CANN_HOME}/set_env.sh" ]; then
    echo "[ERROR] 未找到 CANN 环境: ${CANN_HOME}/set_env.sh" >&2
    echo "        请先安装 CANN，或通过环境变量 CANN_HOME 指定安装路径后重试。" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "${CANN_HOME}/set_env.sh"

# ---------- 2. 检查算子包是否已安装 ----------
OPP_PATH="${ASCEND_OPP_PATH:-${CANN_HOME}/opp}"
if [ ! -d "${OPP_PATH}/vendors/customize/op_api" ]; then
    echo "[ERROR] 未安装算子包: ${OPP_PATH}/vendors/customize/op_api 不存在" >&2
    echo "        请先在工程根目录执行算子包安装: ./build/custom_opp_*.run" >&2
    exit 1
fi

# 设置单算子 API 动态库（libcust_opapi.so）的搜索路径
export LD_LIBRARY_PATH="${OPP_PATH}/vendors/customize/op_api/lib:${LD_LIBRARY_PATH:-}"

# ---------- 3. 编译验证程序 ----------
BUILD_DIR="${SCRIPT_DIR}/build"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCANN_INSTALL_PREFIX="${CANN_HOME}" \
    -DASCEND_OPP_PATH_VAL="${OPP_PATH}"
cmake --build "${BUILD_DIR}" --parallel 4

# ---------- 4. 运行验证程序 ----------
echo "==> 运行 add_custom 验证程序"
"${BUILD_DIR}/execute_add_op"
