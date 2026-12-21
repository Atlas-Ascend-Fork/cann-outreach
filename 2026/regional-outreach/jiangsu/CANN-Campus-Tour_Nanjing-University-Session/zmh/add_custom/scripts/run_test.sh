#!/bin/bash
# ==============================================================================
# add_custom 算子测试入口脚本
#
# 功能：
#   - 检查编译产物是否存在（build/libadd_custom_host.so）；
#   - 运行 Python 测试脚本（scripts/test_add_custom.py）验证算子正确性；
#   - 输出测试结果与日志。
#
# 用法：
#   bash scripts/run_test.sh [测试参数]
#
# 示例：
#   bash scripts/run_test.sh                    # 默认测试 shape=[32, 64]
#   bash scripts/run_test.sh --n2 16 --n1 32  # 自定义 shape
#   bash scripts/run_test.sh --tolerance 1e-2  # 自定义误差容差
#
# 依赖：
#   - 已执行 bash build.sh 编译算子；
#   - Python 3 + numpy；
#   - CANN toolkit 环境（Ascend_TOOLKIT_HOME 或 ASCEND_HOME_PATH）。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"

echo "[run_test] 工程目录: ${PROJECT_DIR}"

# ------------------------------------------------------------------------------
# 1. 检查编译产物
# ------------------------------------------------------------------------------
if [ ! -f "${BUILD_DIR}/libadd_custom_host.so" ]; then
    echo "[run_test] 错误: 未找到算子共享库 ${BUILD_DIR}/libadd_custom_host.so"
    echo "[run_test] 请先执行: bash build.sh"
    exit 1
fi

if [ ! -f "${BUILD_DIR}/add_custom_kernel.o" ]; then
    echo "[run_test] 警告: 未找到 kernel 目标文件 ${BUILD_DIR}/add_custom_kernel.o"
    echo "[run_test] （仅 Host 侧测试可能不受影响）"
fi

echo "[run_test] 编译产物检查通过。"

# ------------------------------------------------------------------------------
# 2. 检查 Python 环境
# ------------------------------------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
    echo "[run_test] 错误: 未找到 python3，请安装 Python 3。"
    exit 1
fi

if ! python3 -c "import numpy" 2>/dev/null; then
    echo "[run_test] 错误: 未找到 numpy，请执行: pip3 install numpy"
    exit 1
fi

echo "[run_test] Python 环境检查通过。"

# ------------------------------------------------------------------------------
# 3. 检查 CANN toolkit 环境（可选，仅提示）
# ------------------------------------------------------------------------------
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ] && [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "[run_test] 警告: 未检测到 ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH。"
    echo "[run_test] 若需调度 NPU 执行算子，请先执行:"
    echo "[run_test]   source /usr/local/Ascend/ascend-toolkit/set_env.sh"
fi

# ------------------------------------------------------------------------------
# 4. 运行测试脚本
# ------------------------------------------------------------------------------
TEST_SCRIPT="${SCRIPT_DIR}/test_add_custom.py"

if [ ! -f "${TEST_SCRIPT}" ]; then
    echo "[run_test] 错误: 未找到测试脚本 ${TEST_SCRIPT}"
    exit 1
fi

echo "[run_test] 开始运行测试: ${TEST_SCRIPT} $*"
python3 "${TEST_SCRIPT}" "$@"
TEST_EXIT_CODE=$?

if [ ${TEST_EXIT_CODE} -eq 0 ]; then
    echo "[run_test] 测试成功。"
else
    echo "[run_test] 测试失败（退出码: ${TEST_EXIT_CODE}）。"
fi

exit ${TEST_EXIT_CODE}
