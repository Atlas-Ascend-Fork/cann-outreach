#!/bin/bash
# =============================================================================
# add_custom 算子端到端验证脚本
#
# 流程:
#   1. 检查 CANN 环境与算子部署状态
#   2. 编译 scripts/verify_add_custom.cpp（依赖部署后的单算子 API 库）
#   3. 运行验证程序，输出 "test pass" 表示验证通过
#
# 前置条件:
#   1) 已执行 ./build.sh 编译算子
#   2) 已执行 ./scripts/install.sh 部署算子包
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

# 加载 CANN 环境变量（若未加载）
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "错误: 未检测到 CANN 安装路径，请先执行: source /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi

CANN_PATH="${ASCEND_HOME_PATH}"
OPP_PATH="${ASCEND_OPP_PATH:-${CANN_PATH}/opp}"
VENDOR_DIR="${OPP_PATH}/vendors/customize"

if [ ! -d "${VENDOR_DIR}" ]; then
    echo "错误: 未找到已部署的自定义算子目录 ${VENDOR_DIR}"
    echo "请先执行: ./build.sh && ./scripts/install.sh"
    exit 1
fi

OUT_BIN="${SCRIPT_DIR}/verify_add_custom_bin"

echo ">>> 编译验证程序 ..."
g++ -std=c++17 "${SCRIPT_DIR}/verify_add_custom.cpp" -o "${OUT_BIN}" \
    -I"${CANN_PATH}/include" \
    -I"${VENDOR_DIR}/op_api/include" \
    -L"${CANN_PATH}/lib64" \
    -L"${VENDOR_DIR}/op_api/lib" \
    -lcust_opapi -lnnopbase -lacl_rt \
    -Wl,-rpath,"${VENDOR_DIR}/op_api/lib" \
    -Wl,-rpath,"${CANN_PATH}/lib64"

echo ">>> 运行 add_custom 算子验证 ..."
"${OUT_BIN}"
