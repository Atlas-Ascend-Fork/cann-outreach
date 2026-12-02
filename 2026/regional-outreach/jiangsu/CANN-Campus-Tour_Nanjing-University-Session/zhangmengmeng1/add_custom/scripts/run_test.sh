#!/bin/bash
# =============================================================
# add_custom 算子端到端验证脚本
# 流程: 加载CANN环境 -> 构建算子 -> 部署算子包 -> 编译并运行测试程序
# 预期最终输出: test pass
# =============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 1. 加载CANN环境变量（若尚未加载则尝试默认安装路径）
if [ -z "${ASCEND_HOME}" ] && [ -f "/usr/local/Ascend/latest/bin/set_env.sh" ]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/latest/bin/set_env.sh
fi

# 2. 构建算子
cd "${OP_ROOT}"
./build.sh

# 3. 部署算子包（默认安装到 $ASCEND_OPP_PATH/vendors/customize/ 下）
RUN_PKG="$(ls build/custom_opp_*.run | head -n 1)"
"${RUN_PKG}"

# 4. 编译测试程序（scripts/test_add_custom）
TEST_DIR="${SCRIPT_DIR}/test_add_custom"
mkdir -p "${TEST_DIR}/build"
cd "${TEST_DIR}/build"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j

# 5. 运行测试程序，预期输出 "test pass"
"${TEST_DIR}/output/execute_add_op"
