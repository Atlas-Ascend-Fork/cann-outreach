#!/usr/bin/env bash
# =============================================================================
# add_custom 算子验证脚本（ACL 单算子 API / aclnn 验证）
#
# 前置条件：
#   1. 已加载 CANN 环境变量：source /usr/local/Ascend/cann/set_env.sh
#   2. 算子已编译并部署（./build/custom_opp_*.run 已执行）
#
# 用法：
#   bash scripts/run_test.sh
#
# 验证通过标志：终端输出 "test pass"
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# CANN 安装路径（可用环境变量 CANN_INSTALL_PREFIX 覆盖）
CANN_PREFIX="${CANN_INSTALL_PREFIX:-/usr/local/Ascend/cann}"

cd "${SCRIPT_DIR}/test_aclnn"
mkdir -p build
cd build
cmake ../ -DCANN_INSTALL_PREFIX="${CANN_PREFIX}"
make -j

cd "${SCRIPT_DIR}/test_aclnn"
./output/execute_add_op
