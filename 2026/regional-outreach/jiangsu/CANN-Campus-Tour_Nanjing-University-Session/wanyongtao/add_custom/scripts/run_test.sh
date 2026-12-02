#!/bin/bash
# add_custom 算子验证脚本：编译并运行 aclnn 单算子调用测试程序
# 前置条件：
#   1. 已安装 CANN Toolkit 并可 source 到 set_env.sh
#   2. 算子包已部署（在工程根目录执行 ./build/custom_opp_*.run）
# 用法：bash scripts/run_test.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"

# 1. 加载 CANN 环境变量
if [ -f "${CANN_HOME}/set_env.sh" ]; then
    source "${CANN_HOME}/set_env.sh"
else
    echo "[ERROR] 未找到 ${CANN_HOME}/set_env.sh，请确认 CANN 安装路径或设置 ASCEND_HOME_PATH"
    exit 1
fi

# 2. 检查算子包是否已部署
OP_API_DIR="${CANN_HOME}/opp/vendors/customize/op_api"
if [ ! -d "${OP_API_DIR}" ]; then
    echo "[ERROR] 未检测到已部署的算子包（${OP_API_DIR}），请先在工程根目录执行: ./build/custom_opp_*.run"
    exit 1
fi
export LD_LIBRARY_PATH="${OP_API_DIR}/lib:${LD_LIBRARY_PATH:-}"

# 3. 编译验证程序
echo "[INFO] Building test program..."
cmake -S "${SCRIPT_DIR}" -B "${SCRIPT_DIR}/build" -DCANN_INSTALL_PREFIX="${CANN_HOME}" > /dev/null
cmake --build "${SCRIPT_DIR}/build" -j8

# 4. 运行验证
echo "[INFO] Running test..."
"${SCRIPT_DIR}/output/execute_add_op"
